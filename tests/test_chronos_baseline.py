from __future__ import annotations

import builtins
import csv
import hashlib
import io
import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

from chronos_baseline import (
    ChronosUnavailableError,
    benchmark_day,
    load_chronos_pipeline,
    model_provenance,
    read_paired_csv,
    write_benchmark,
)
from gridreserve.importer import PACIFIC, SeriesData, SourceDigest, expected_utc_hours


class FakePipeline:
    def __init__(self, forecast_start: float = 200.0) -> None:
        self.contexts: list[list[float]] = []
        self.horizons: list[int] = []
        self.forecast_start = forecast_start

    def predict_quantiles(self, inputs, *, prediction_length, quantile_levels, cross_learning):
        self.contexts.append(list(inputs[0]))
        self.horizons.append(prediction_length)
        self.asserted_quantiles = quantile_levels
        # Official API shape: list[Tensor] with (variates, horizon, quantiles).
        values = [[[self.forecast_start + i] for i in range(prediction_length)]]
        return [values], [None]


def series(role: str, start: date, end: date, *, offset: int) -> SeriesData:
    hours = expected_utc_hours(start, end)
    values = {hour: float(offset + index) for index, hour in enumerate(hours)}
    source = SourceDigest(role, f"{role.lower()}.zip", "a" * 64, "series.csv", "b" * 64, len(values))
    return SeriesData(role, start, end, values, source)


class ChronosBaselineTests(unittest.TestCase):
    @staticmethod
    def make_combined_input(root: Path) -> tuple[Path, Path]:
        start, end = date(2025, 3, 7), date(2025, 3, 9)
        hours = expected_utc_hours(start, end)
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["interval_start_utc", "forecast_mw", "actual_mw", "error_mw"])
        for index, hour in enumerate(hours):
            forecast, actual = 2000 + index, 1000 + index
            writer.writerow([hour.isoformat().replace("+00:00", "Z"), forecast, actual, actual - forecast])
        segment_csv_bytes = stream.getvalue().encode()
        segment_csv = root / "segment.csv"
        segment_manifest_path = root / "segment.csv.manifest.json"
        segment_csv.write_bytes(segment_csv_bytes)
        source = lambda role: {
            "role": role, "filename": f"{role.lower()}.zip", "zip_sha256": "a" * 64,
            "csv_member": "rows.csv", "csv_sha256": "b" * 64, "row_count": len(hours),
        }
        segment_manifest = {
            "schema_version": 1,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "paired_row_count": len(hours),
            "paired_csv_sha256": hashlib.sha256(segment_csv_bytes).hexdigest(),
            "sources": {"actual": source("ACTUAL"), "forecast": source("DAM")},
        }
        segment_manifest_bytes = (json.dumps(segment_manifest, sort_keys=True) + "\n").encode()
        segment_manifest_path.write_bytes(segment_manifest_bytes)
        combined = root / "paired.csv"
        combined.write_bytes(segment_csv_bytes)
        combined_manifest = {
            "schema_version": 1,
            "paired_row_count": len(hours),
            "paired_csv_sha256": hashlib.sha256(segment_csv_bytes).hexdigest(),
            "segments": [{
                "csv": segment_csv.name,
                "csv_sha256": hashlib.sha256(segment_csv_bytes).hexdigest(),
                "manifest": segment_manifest_path.name,
                "manifest_sha256": hashlib.sha256(segment_manifest_bytes).hexdigest(),
                "start_date": start.isoformat(), "end_date": end.isoformat(), "hours": len(hours),
            }],
        }
        combined_manifest_path = root / "paired.csv.manifest.json"
        combined_manifest_path.write_text(json.dumps(combined_manifest))
        return combined, combined_manifest_path

    def test_context_stops_at_d_minus_2_and_dst_target_aligns(self) -> None:
        actual = series("ACTUAL", date(2025, 3, 7), date(2025, 3, 10), offset=1000)
        operator = series("DAM", date(2025, 3, 7), date(2025, 3, 10), offset=2000)
        pipeline = FakePipeline()
        rows = benchmark_day(actual, operator, "2025-03-09", pipeline)

        self.assertEqual(len(rows), 23)
        self.assertEqual(pipeline.horizons, [47])  # Mar 8 (24h) + Mar 9 (23h)
        self.assertEqual(len(pipeline.contexts[0]), 24)
        self.assertEqual(pipeline.contexts[0], [float(1000 + i) for i in range(24)])
        self.assertEqual(rows[0].interval_start_utc, "2025-03-09T08:00:00Z")
        self.assertEqual(rows[-1].interval_start_utc, "2025-03-10T06:00:00Z")
        self.assertEqual(rows[0].chronos_median_mw, 224.0)
        self.assertEqual(rows[0].operator_forecast_mw, float(operator.values[datetime(2025, 3, 9, 8, tzinfo=timezone.utc)]))
        self.assertEqual(pipeline.asserted_quantiles, [0.5])

    def test_fake_pipeline_runs_when_numpy_is_unavailable(self) -> None:
        actual = series("ACTUAL", date(2025, 3, 7), date(2025, 3, 9), offset=1000)
        operator = series("DAM", date(2025, 3, 7), date(2025, 3, 9), offset=2000)
        real_import = builtins.__import__

        def import_without_numpy(name, *args, **kwargs):
            if name == "numpy":
                raise ImportError("mocked missing optional dependency")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_numpy):
            rows = benchmark_day(actual, operator, "2025-03-09", FakePipeline())

        self.assertEqual(len(rows), 23)

    def test_changing_withheld_and_future_actuals_cannot_change_model_context(self) -> None:
        actual = series("ACTUAL", date(2025, 3, 7), date(2025, 3, 10), offset=1000)
        operator = series("DAM", date(2025, 3, 7), date(2025, 3, 10), offset=2000)
        first_pipeline = FakePipeline()
        first_rows = benchmark_day(actual, operator, date(2025, 3, 9), first_pipeline)

        changed = dict(actual.values)
        cutoff = date(2025, 3, 7)
        for hour in changed:
            if hour.astimezone(PACIFIC).date() > cutoff:
                changed[hour] = 9_999_999.0
        changed_actual = SeriesData(actual.role, actual.start_date, actual.end_date, changed, actual.source)
        second_pipeline = FakePipeline()
        second_rows = benchmark_day(changed_actual, operator, date(2025, 3, 9), second_pipeline)

        self.assertEqual(first_pipeline.contexts, second_pipeline.contexts)
        self.assertEqual(
            [row.chronos_median_mw for row in first_rows],
            [row.chronos_median_mw for row in second_rows],
        )
        self.assertEqual({row.actual_mw for row in second_rows}, {9_999_999.0})

    def test_rejects_missing_context_or_evaluation_hours(self) -> None:
        actual = series("ACTUAL", date(2025, 3, 7), date(2025, 3, 9), offset=1000)
        operator = series("DAM", date(2025, 3, 7), date(2025, 3, 9), offset=2000)
        missing_context = dict(actual.values)
        del missing_context[min(missing_context)]
        sparse = SeriesData(actual.role, actual.start_date, actual.end_date, missing_context, actual.source)
        with self.assertRaisesRegex(ValueError, "missing a context hour"):
            benchmark_day(sparse, operator, date(2025, 3, 9), FakePipeline())
        with self.assertRaisesRegex(ValueError, "insufficient ACTUAL history"):
            benchmark_day(actual, operator, date(2025, 3, 8), FakePipeline())

    def test_rejects_nonpositive_model_forecasts_before_writing_benchmark(self) -> None:
        actual = series("ACTUAL", date(2025, 3, 7), date(2025, 3, 9), offset=1000)
        operator = series("DAM", date(2025, 3, 7), date(2025, 3, 9), offset=2000)

        for forecast_start in (-1.0, 0.0):
            with self.subTest(forecast_start=forecast_start):
                with self.assertRaisesRegex(ChronosUnavailableError, "finite, positive MW forecasts"):
                    benchmark_day(
                        actual,
                        operator,
                        date(2025, 3, 9),
                        FakePipeline(forecast_start=forecast_start),
                    )

    def test_offline_missing_dependency_message_is_actionable(self) -> None:
        real_import = builtins.__import__

        def import_without_chronos(name, *args, **kwargs):
            if name == "chronos":
                raise ImportError("mocked missing optional dependency")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_chronos):
            with self.assertRaisesRegex(ChronosUnavailableError, "No API credentials"):
                load_chronos_pipeline()

    def test_provenance_identifies_model_and_cpu(self) -> None:
        provenance = model_provenance(FakePipeline(), "abc123")
        self.assertEqual(provenance["model_id"], "amazon/chronos-3-tiny")
        self.assertEqual(provenance["revision_requested"], "abc123")
        self.assertEqual(provenance["device"], "cpu")

    def test_output_manifest_records_protocol_and_source_provenance(self) -> None:
        actual = series("ACTUAL", date(2025, 3, 7), date(2025, 3, 9), offset=1000)
        operator = series("DAM", date(2025, 3, 7), date(2025, 3, 9), offset=2000)
        rows = benchmark_day(actual, operator, date(2025, 3, 9), FakePipeline())
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "benchmark.csv"
            manifest_path = write_benchmark(
                rows, output, model_provenance(FakePipeline()), actual=actual, operator_forecast=operator
            )
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["evaluation_protocol"]["row_count"], 23)
            self.assertEqual(manifest["evaluation_protocol"]["withheld_day"], "evaluation operating date minus 1 calendar day")
            self.assertEqual(manifest["sources"]["actual"]["zip_sha256"], "a" * 64)
            self.assertTrue(manifest["evaluation_protocol"]["csv_sha256"])

    def test_reads_validated_combined_csv_and_segment_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            paired_path, manifest_path = self.make_combined_input(Path(temp))
            actual, operator = read_paired_csv(paired_path, manifest_path)
            self.assertEqual((actual.start_date, actual.end_date), (date(2025, 3, 7), date(2025, 3, 9)))
            self.assertEqual(len(actual.values), 71)
            self.assertEqual(actual.source.source_archives_by_segment[0]["source"]["role"], "ACTUAL")
            self.assertEqual(operator.source.source_archives_by_segment[0]["source"]["role"], "DAM")
            pipeline = FakePipeline()
            self.assertEqual(len(benchmark_day(actual, operator, date(2025, 3, 9), pipeline)), 23)
            self.assertEqual(len(pipeline.contexts[0]), 24)

    def test_rejects_segment_hash_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            paired_path, manifest_path = self.make_combined_input(Path(temp))
            (Path(temp) / "segment.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "segment 1 file hash"):
                read_paired_csv(paired_path, manifest_path)


if __name__ == "__main__":
    unittest.main()
