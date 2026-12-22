"""Leakage-aware local Chronos-3 Tiny CPU benchmark adapter.

Chronos is optional. Install ``chronos-forecasting>=3.0`` and cache the model
weights before running offline. The evaluation protocol deliberately withholds
the previous operating day: a date D forecast can see ACTUAL only through D-2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Sequence

from gridreserve.importer import (
    ImportValidationError,
    SeriesData,
    expected_utc_hours,
    read_series_zip,
)

MODEL_ID = "amazon/chronos-3-tiny"
UTC = timezone.utc
MEDIAN = 0.5


class ChronosUnavailableError(RuntimeError):
    """Raised when optional Chronos software or model weights are unavailable."""


@dataclass(frozen=True)
class BenchmarkRow:
    evaluation_date: str
    interval_start_utc: str
    chronos_median_mw: float
    operator_forecast_mw: float
    actual_mw: float


@dataclass(frozen=True)
class PairedInputLineage:
    role: str
    filename: str
    paired_csv_sha256: str
    combined_manifest_sha256: str
    source_archives_by_segment: tuple[dict[str, Any], ...]


def _as_date(value: str | date, label: str) -> date:
    if isinstance(value, datetime):
        raise ImportValidationError(f"{label} must be a date, not a datetime")
    if isinstance(value, date):
        return value
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ImportValidationError(f"{label} must use YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ImportValidationError(f"{label} must use YYYY-MM-DD")
    return parsed


def load_chronos_pipeline(revision: str | None = None) -> Any:
    """Load official Chronos-3 Tiny on CPU; never requires credentials."""
    try:
        from chronos import Chronos3Pipeline
    except ImportError as exc:
        raise ChronosUnavailableError(
            "Chronos is not installed. Install it with `python -m pip install 'chronos-forecasting>=3.0'`; "
            "for offline use, cache amazon/chronos-3-tiny first. No API credentials are used."
        ) from exc
    options: dict[str, str] = {"device_map": "cpu"}
    if revision:
        options["revision"] = revision
    try:
        return Chronos3Pipeline.from_pretrained(MODEL_ID, **options)
    except Exception as exc:
        raise ChronosUnavailableError(
            f"Could not load {MODEL_ID} on CPU (revision={revision or 'default'}). "
            "For offline use, download/cache the model before disconnecting; this benchmark does not use credentials. "
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc


def _model_output_values(pipeline: Any, history: list[float], horizon: int) -> list[float]:
    try:
        try:
            import numpy as np
        except ImportError:
            # Fake pipelines keep the offline core tests independent of the model stack.
            history_input = history
        else:
            history_input = np.asarray(history, dtype=np.float32)

        quantiles, _ = pipeline.predict_quantiles(
            [history_input],
            prediction_length=horizon,
            quantile_levels=[MEDIAN],
            cross_learning=False,
        )
        # Official Chronos-3 returns one (variates, horizon, quantiles) tensor
        # per input. With one univariate item and the median-only request, this
        # becomes exactly one value per forecast step.
        output = quantiles[0]
        if hasattr(output, "detach"):
            output = output.detach().cpu().numpy()
        if hasattr(output, "tolist"):
            output = output.tolist()
        while isinstance(output, list) and len(output) == 1:
            output = output[0]
        values = [float(value[0] if isinstance(value, (list, tuple)) else value) for value in output]
    except Exception as exc:
        raise ChronosUnavailableError(f"Chronos-3 inference failed: {type(exc).__name__}: {exc}") from exc
    if len(values) != horizon or any(
        not math.isfinite(value) or value <= 0 for value in values
    ):
        raise ChronosUnavailableError(
            f"Chronos-3 returned {len(values)} values; expected {horizon} finite, positive MW forecasts"
        )
    return values


def benchmark_day(
    actual: SeriesData,
    operator_forecast: SeriesData,
    evaluation_date: str | date,
    pipeline: Any,
) -> list[BenchmarkRow]:
    """Forecast one Pacific day with a strict D-2 actual-history cutoff.

    The ACTUAL values for the evaluation date are read only after inference for
    scoring. Neither D-1 nor D onward enters the model context.
    """
    day = _as_date(evaluation_date, "evaluation_date")
    if actual.role != "ACTUAL" or operator_forecast.role != "DAM":
        raise ImportValidationError("benchmark_day requires ACTUAL history and a DAM operator forecast")
    if day - timedelta(days=2) < actual.start_date:
        raise ImportValidationError(f"insufficient ACTUAL history before {day}; need history through {day - timedelta(days=2)}")
    if day > actual.end_date or not operator_forecast.start_date <= day <= operator_forecast.end_date:
        raise ImportValidationError(f"ACTUAL and DAM inputs must include evaluation date {day}")

    cutoff_date = day - timedelta(days=2)
    context_hours = expected_utc_hours(actual.start_date, cutoff_date)
    context_keys = set(context_hours)
    if not context_keys.issubset(actual.values):
        missing = sorted(context_keys - set(actual.values))[0]
        raise ImportValidationError(f"ACTUAL history is missing a context hour: {missing.isoformat()}")

    target_hours = expected_utc_hours(day, day)
    if any(hour not in actual.values for hour in target_hours):
        raise ImportValidationError(f"ACTUAL is incomplete for evaluation date {day}")
    if any(hour not in operator_forecast.values for hour in target_hours):
        raise ImportValidationError(f"DAM operator forecast is incomplete for evaluation date {day}")

    # Forecast the withheld D-1 and target D continuously in UTC. This naturally
    # yields 47/48/49 steps as the two local dates cross a DST boundary.
    first_forecast_hour = context_hours[-1] + timedelta(hours=1)
    target_end = target_hours[-1] + timedelta(hours=1)
    horizon = int((target_end - first_forecast_hour) / timedelta(hours=1))
    skip_steps = int((target_hours[0] - first_forecast_hour) / timedelta(hours=1))
    context_values = [float(actual.values[hour]) for hour in context_hours]
    predictions = _model_output_values(pipeline, context_values, horizon)
    target_predictions = predictions[skip_steps : skip_steps + len(target_hours)]
    if len(target_predictions) != len(target_hours):
        raise ChronosUnavailableError("Chronos forecast horizon did not cover the target operating day")

    return [
        BenchmarkRow(
            evaluation_date=day.isoformat(),
            interval_start_utc=hour.astimezone(UTC).isoformat().replace("+00:00", "Z"),
            chronos_median_mw=prediction,
            operator_forecast_mw=float(operator_forecast.values[hour]),
            actual_mw=float(actual.values[hour]),
        )
        for hour, prediction in zip(target_hours, target_predictions, strict=True)
    ]


def _weight_fingerprint(pipeline: Any) -> str | None:
    """Hash loaded model tensors so each output identifies the exact weights."""
    model = getattr(pipeline, "model", None)
    if model is None or not callable(getattr(model, "state_dict", None)):
        return None
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def model_provenance(pipeline: Any, revision_requested: str | None = None) -> dict[str, Any]:
    """Return package, resolved model revision, and loaded-weight fingerprint."""
    try:
        package_version = importlib.metadata.version("chronos-forecasting")
    except importlib.metadata.PackageNotFoundError:
        package_version = "unknown (mock or nonstandard installation)"
    model = getattr(pipeline, "model", None)
    config = getattr(model, "config", None)
    resolved_revision = getattr(config, "_commit_hash", None)
    if resolved_revision is None:
        resolved_revision = getattr(pipeline, "_commit_hash", None)
    if resolved_revision is None:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached_config = try_to_load_from_cache(
                MODEL_ID, "config.json", revision=revision_requested or "main"
            )
            if isinstance(cached_config, str):
                parts = Path(cached_config).parts
                if "snapshots" in parts:
                    resolved_revision = parts[parts.index("snapshots") + 1]
        except (ImportError, OSError, ValueError):
            pass
    return {
        "model_id": MODEL_ID,
        "revision_requested": revision_requested or "main",
        "revision_resolved": resolved_revision,
        "weights_sha256": _weight_fingerprint(pipeline),
        "chronos_forecasting_version": package_version,
        "device": "cpu",
    }


def _safe_manifest_member(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ImportValidationError(f"combined manifest has an unsafe {label} path")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ImportValidationError(f"combined manifest {label} escapes its directory") from exc
    return candidate


def read_paired_csv(path: str | Path, manifest_path: str | Path | None = None) -> tuple[SeriesData, SeriesData]:
    """Load a hash-verified combined CSV and its segment lineage manifest."""
    csv_path = Path(path)
    sidecar = Path(manifest_path) if manifest_path else csv_path.with_suffix(csv_path.suffix + ".manifest.json")
    try:
        payload = csv_path.read_bytes()
        manifest_payload = sidecar.read_bytes()
        manifest = json.loads(manifest_payload)
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportValidationError(f"cannot read paired CSV and manifest: {exc}") from exc
    csv_digest = hashlib.sha256(payload).hexdigest()
    manifest_digest = hashlib.sha256(manifest_payload).hexdigest()
    if manifest.get("schema_version") != 1 or manifest.get("paired_csv_sha256") != csv_digest:
        raise ImportValidationError("paired CSV hash or manifest schema does not match")

    segments = manifest.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ImportValidationError("combined manifest must list validated source segments")
    segment_sources: list[dict[str, Any]] = []
    segment_records: list[tuple[str, str, str, str]] = []
    expected_segment_start: date | None = None
    total_hours = 0
    for index, segment in enumerate(segments, start=1):
        try:
            segment_start = _as_date(segment["start_date"], "segment start_date")
            segment_end = _as_date(segment["end_date"], "segment end_date")
            expected_hours = expected_utc_hours(segment_start, segment_end)
            declared_hours = int(segment["hours"])
            segment_csv = _safe_manifest_member(sidecar.parent, segment["csv"], "segment CSV")
            segment_manifest = _safe_manifest_member(sidecar.parent, segment["manifest"], "segment manifest")
            segment_csv_bytes = segment_csv.read_bytes()
            segment_manifest_bytes = segment_manifest.read_bytes()
            segment_meta = json.loads(segment_manifest_bytes)
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            raise ImportValidationError(f"invalid segment {index} in combined manifest: {exc}") from exc
        if expected_segment_start is not None and segment_start != expected_segment_start:
            raise ImportValidationError("combined manifest segments have a date gap or overlap")
        if segment_start > segment_end or declared_hours != len(expected_hours):
            raise ImportValidationError(f"segment {index} has an invalid date range or hour count")
        actual_csv_hash = hashlib.sha256(segment_csv_bytes).hexdigest()
        actual_manifest_hash = hashlib.sha256(segment_manifest_bytes).hexdigest()
        if actual_csv_hash != segment.get("csv_sha256") or actual_manifest_hash != segment.get("manifest_sha256"):
            raise ImportValidationError(f"segment {index} file hash does not match combined manifest")
        if (
            segment_meta.get("schema_version") != 1
            or segment_meta.get("paired_csv_sha256") != actual_csv_hash
            or segment_meta.get("paired_row_count") != declared_hours
            or segment_meta.get("start_date") != segment_start.isoformat()
            or segment_meta.get("end_date") != segment_end.isoformat()
        ):
            raise ImportValidationError(f"segment {index} lineage manifest does not validate")
        try:
            segment_reader = csv.DictReader(io.StringIO(segment_csv_bytes.decode("utf-8-sig"), newline=""))
            segment_columns = ["interval_start_utc", "forecast_mw", "actual_mw", "error_mw"]
            if segment_reader.fieldnames != segment_columns:
                raise ValueError("unexpected paired CSV header")
            rows_in_segment = list(segment_reader)
            if len(rows_in_segment) != declared_hours or any(
                None in row or any(value is None for value in row.values()) for row in rows_in_segment
            ):
                raise ValueError("segment paired CSV row count or shape is invalid")
            segment_records.extend(tuple(row[column] for column in segment_columns) for row in rows_in_segment)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ImportValidationError(f"segment {index} paired CSV is malformed: {exc}") from exc
        sources = segment_meta.get("sources", {})
        if set(sources) != {"actual", "forecast"}:
            raise ImportValidationError(f"segment {index} lacks ACTUAL and DAM source provenance")
        for role, source in sources.items():
            expected_role = "ACTUAL" if role == "actual" else "DAM"
            if source.get("role") != expected_role or source.get("row_count") != declared_hours:
                raise ImportValidationError(f"segment {index} has invalid {role} source metadata")
            segment_sources.append({"segment": index, "start_date": segment_start.isoformat(),
                                    "end_date": segment_end.isoformat(), "source": source})
        expected_segment_start = segment_end + timedelta(days=1)
        total_hours += declared_hours
    assert expected_segment_start is not None
    start_date = _as_date(segments[0]["start_date"], "segment start_date")
    end_date = _as_date(segments[-1]["end_date"], "segment end_date")
    expected_all_hours = expected_utc_hours(start_date, end_date)
    if total_hours != len(expected_all_hours) or manifest.get("paired_row_count") != total_hours:
        raise ImportValidationError("combined manifest row count does not match its segment coverage")

    try:
        text = payload.decode("utf-8-sig", errors="strict")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        required = {"interval_start_utc", "forecast_mw", "actual_mw", "error_mw"}
        if reader.fieldnames is None or set(reader.fieldnames) != required:
            raise ImportValidationError("paired CSV must contain interval_start_utc, forecast_mw, actual_mw, error_mw")
        forecast_values: dict[datetime, Decimal] = {}
        actual_values: dict[datetime, Decimal] = {}
        combined_records: list[tuple[str, str, str, str]] = []
        expected_iter = iter(expected_all_hours)
        row_count = 0
        for row_number, row in enumerate(reader, start=2):
            try:
                timestamp = datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00"))
                if timestamp.tzinfo is None or timestamp.utcoffset() != timedelta(0):
                    raise ValueError("timestamp must be explicitly UTC")
                timestamp = timestamp.astimezone(UTC)
                expected_timestamp = next(expected_iter)
                forecast_mw = Decimal(row["forecast_mw"])
                actual_mw = Decimal(row["actual_mw"])
                error_mw = Decimal(row["error_mw"])
                if timestamp != expected_timestamp:
                    raise ValueError("UTC starts are not unique, sorted and continuous")
                if any(not v.is_finite() or v <= 0 for v in (forecast_mw, actual_mw)):
                    raise ValueError("forecast and actual MW must be finite and positive")
                if error_mw != actual_mw - forecast_mw:
                    raise ValueError("error_mw does not equal actual_mw minus forecast_mw")
            except (KeyError, ValueError, InvalidOperation, StopIteration) as exc:
                raise ImportValidationError(f"invalid paired CSV row {row_number}: {exc}") from exc
            forecast_values[timestamp] = forecast_mw
            actual_values[timestamp] = actual_mw
            combined_records.append(tuple(row[column] for column in (
                "interval_start_utc", "forecast_mw", "actual_mw", "error_mw"
            )))
            row_count += 1
    except UnicodeDecodeError as exc:
        raise ImportValidationError("paired CSV must be UTF-8 encoded") from exc
    if row_count != total_hours:
        raise ImportValidationError(f"paired CSV has {row_count} rows; manifest declares {total_hours}")
    if combined_records != segment_records:
        raise ImportValidationError("combined paired CSV rows do not match the hash-verified segments")

    actual_source = PairedInputLineage("ACTUAL", csv_path.name, csv_digest, manifest_digest,
                                       tuple(s for s in segment_sources if s["source"]["role"] == "ACTUAL"))
    forecast_source = PairedInputLineage("DAM", csv_path.name, csv_digest, manifest_digest,
                                         tuple(s for s in segment_sources if s["source"]["role"] == "DAM"))
    actual = SeriesData("ACTUAL", start_date, end_date, actual_values, actual_source)  # type: ignore[arg-type]
    forecast = SeriesData("DAM", start_date, end_date, forecast_values, forecast_source)  # type: ignore[arg-type]
    return actual, forecast


def write_benchmark(
    rows: Sequence[BenchmarkRow],
    output_path: str | Path,
    provenance: dict[str, Any],
    *,
    actual: SeriesData,
    operator_forecast: SeriesData,
) -> Path:
    """Write benchmark CSV and a manifest with protocol and source lineage."""
    if not rows:
        raise ImportValidationError("benchmark produced no evaluation rows")
    output = Path(output_path)
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = __import__("io").StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(asdict(rows[0])), lineterminator="\n")
    writer.writeheader()
    writer.writerows(asdict(row) for row in rows)
    payload = stream.getvalue().encode("utf-8")
    manifest_data = {
        "schema_version": 1,
        "model": provenance,
        "evaluation_protocol": {
            "timezone": "America/Los_Angeles",
            "history_cutoff": "evaluation operating date minus 2 calendar days, inclusive",
            "withheld_day": "evaluation operating date minus 1 calendar day",
            "point_forecast": "Chronos-3 median quantile (0.5)",
            "pairing_key": "UTC interval start",
            "evaluation_days": sorted({row.evaluation_date for row in rows}),
            "row_count": len(rows),
            "csv_sha256": hashlib.sha256(payload).hexdigest(),
        },
        "sources": {
            "actual": asdict(actual.source) if is_dataclass(actual.source) else actual.source,
            "operator_forecast": asdict(operator_forecast.source)
            if is_dataclass(operator_forecast.source) else operator_forecast.source,
        },
    }
    manifest_payload = (json.dumps(manifest_data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    for destination, content in ((output, payload), (manifest, manifest_payload)):
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=output.parent, delete=False) as handle:
                temporary = handle.name
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        except OSError as exc:
            if temporary and os.path.exists(temporary):
                os.unlink(temporary)
            raise ImportValidationError(f"cannot write benchmark output {destination}: {exc}") from exc
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-csv", type=Path, help="hash-verified combined paired CSV")
    parser.add_argument("--manifest", type=Path, help="combined CSV segment manifest (defaults to CSV sidecar)")
    parser.add_argument("--actual", type=Path, help="ACTUAL SLD_FCST ZIP")
    parser.add_argument("--forecast", type=Path, help="DAM SLD_FCST ZIP")
    parser.add_argument("--data-start", help="first Pacific operating date in both ZIPs")
    parser.add_argument("--data-end", help="last Pacific operating date in both ZIPs")
    parser.add_argument("--eval-start", required=True, help="first evaluation date (YYYY-MM-DD)")
    parser.add_argument("--eval-end", required=True, help="last evaluation date (YYYY-MM-DD)")
    parser.add_argument("--output", type=Path, default=Path("data/chronos/benchmark.csv"))
    parser.add_argument("--revision", help="optional Hugging Face model commit or tag to pin")
    return parser


def main(argv: list[str] | None = None, *, pipeline: Any | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        zip_mode = args.actual is not None or args.forecast is not None
        if args.paired_csv is not None and zip_mode:
            raise ImportValidationError("choose --paired-csv or both --actual and --forecast ZIPs")
        if args.paired_csv is not None:
            actual, operator = read_paired_csv(args.paired_csv, args.manifest)
            start, end = actual.start_date, actual.end_date
        else:
            if not args.actual or not args.forecast or not args.data_start or not args.data_end:
                raise ImportValidationError("ZIP mode requires --actual, --forecast, --data-start and --data-end")
            start = _as_date(args.data_start, "data-start")
            end = _as_date(args.data_end, "data-end")
            actual = read_series_zip(args.actual, "ACTUAL", start, end)
            operator = read_series_zip(args.forecast, "DAM", start, end)
        eval_start = _as_date(args.eval_start, "eval-start")
        eval_end = _as_date(args.eval_end, "eval-end")
        if eval_start > eval_end:
            raise ImportValidationError("eval-start must be on or before eval-end")
        if eval_start < start + timedelta(days=2) or eval_end > end:
            raise ImportValidationError("evaluation range needs two prior history days and must fit the ZIP date range")
        active_pipeline = pipeline if pipeline is not None else load_chronos_pipeline(args.revision)
        evaluation_dates: list[date] = []
        current = eval_start
        while current <= eval_end:
            evaluation_dates.append(current)
            current += timedelta(days=1)
        rows = [
            row
            for evaluation_date in evaluation_dates
            for row in benchmark_day(actual, operator, evaluation_date, active_pipeline)
        ]
        manifest = write_benchmark(
            rows,
            args.output,
            model_provenance(active_pipeline, args.revision),
            actual=actual,
            operator_forecast=operator,
        )
    except (ImportValidationError, ChronosUnavailableError) as exc:
        print(f"chronos-baseline: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {len(rows)} aligned hourly comparisons to {args.output}")
    print(f"Model and source provenance -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
