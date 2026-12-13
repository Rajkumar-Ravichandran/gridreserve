"""Score Chronos against paired operator and previous-week forecasts.

The benchmark contains one complete Pacific evaluation day per date. The
previous-week baseline is the validated paired-history ACTUAL at exactly
``interval_start_utc - 7 days``. No evaluation-day actual is used to construct
that forecast. Metrics are reported without selecting or declaring a winner.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
import io
import json
import math
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

from combine_pairs import combine

UTC = timezone.utc
PACIFIC = ZoneInfo("America/Los_Angeles")
BENCHMARK_FIELDS = [
    "evaluation_date",
    "interval_start_utc",
    "chronos_median_mw",
    "operator_forecast_mw",
    "actual_mw",
]
PAIRED_FIELDS = ["interval_start_utc", "forecast_mw", "actual_mw", "error_mw"]
WEEK = timedelta(days=7)


class ForecastComparisonError(ValueError):
    """Raised when forecast inputs cannot be compared as a complete pair."""


def _parse_date(value: str, row_number: int) -> date:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ForecastComparisonError(
            f"benchmark row {row_number}: evaluation_date must use YYYY-MM-DD"
        ) from exc
    if parsed.isoformat() != value:
        raise ForecastComparisonError(
            f"benchmark row {row_number}: evaluation_date must use YYYY-MM-DD"
        )
    return parsed


def _parse_utc_hour(value: str, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ForecastComparisonError(f"{label}: invalid ISO timestamp {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ForecastComparisonError(f"{label}: timestamp must include a UTC offset")
    if parsed.minute or parsed.second or parsed.microsecond:
        raise ForecastComparisonError(f"{label}: timestamp must be an exact UTC hour")
    return parsed.astimezone(UTC)


def _positive_finite_decimal(value: str, label: str) -> tuple[Decimal, float]:
    try:
        decimal_value = Decimal(value)
        float_value = float(decimal_value)
    except (InvalidOperation, TypeError, ValueError, OverflowError) as exc:
        raise ForecastComparisonError(f"{label}: expected a positive finite number") from exc
    if (
        not decimal_value.is_finite()
        or decimal_value <= 0
        or not math.isfinite(float_value)
        or float_value <= 0
    ):
        raise ForecastComparisonError(f"{label}: expected a positive finite number")
    return decimal_value, float_value


def _expected_day_hours(day: date) -> list[datetime]:
    start = datetime.combine(day, time.min, tzinfo=PACIFIC).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=PACIFIC).astimezone(UTC)
    hours: list[datetime] = []
    current = start
    while current < end:
        hours.append(current)
        current += timedelta(hours=1)
    return hours


def _load_benchmark(path: Path) -> list[dict[str, Any]]:
    try:
        stream = path.open("r", newline="", encoding="utf-8-sig")
    except OSError as exc:
        raise ForecastComparisonError(f"cannot read benchmark CSV {path}: {exc}") from exc

    scored: list[dict[str, Any]] = []
    seen: set[datetime] = set()
    days: dict[date, list[datetime]] = {}
    previous: datetime | None = None
    try:
        with stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != BENCHMARK_FIELDS:
                raise ForecastComparisonError(
                    "benchmark CSV columns must be exactly: " + ", ".join(BENCHMARK_FIELDS)
                )
            for row_number, row in enumerate(reader, start=2):
                if None in row or any(value is None or value == "" for value in row.values()):
                    raise ForecastComparisonError(f"benchmark row {row_number}: malformed or empty field")

                day = _parse_date(row["evaluation_date"], row_number)
                label = f"benchmark row {row_number} interval_start_utc"
                instant = _parse_utc_hour(row["interval_start_utc"], label)
                if instant in seen:
                    raise ForecastComparisonError(f"benchmark row {row_number}: duplicate UTC hour {instant.isoformat()}")
                if previous is not None and instant < previous:
                    raise ForecastComparisonError(f"benchmark row {row_number}: UTC hours are out of order")
                if instant.astimezone(PACIFIC).date() != day:
                    raise ForecastComparisonError(
                        f"benchmark row {row_number}: interval does not belong to evaluation_date {day} in America/Los_Angeles"
                    )

                values: dict[str, float] = {}
                decimals: dict[str, Decimal] = {}
                for column in ("chronos_median_mw", "operator_forecast_mw", "actual_mw"):
                    decimal_value, float_value = _positive_finite_decimal(
                        row[column], f"benchmark row {row_number} {column}"
                    )
                    decimals[column] = decimal_value
                    values[column] = float_value

                scored.append({"date": day, "instant": instant, "values": values, "decimals": decimals})
                seen.add(instant)
                days.setdefault(day, []).append(instant)
                previous = instant
    except (OSError, csv.Error, UnicodeError) as exc:
        raise ForecastComparisonError(f"cannot parse benchmark CSV {path}: {exc}") from exc

    if not scored:
        raise ForecastComparisonError("benchmark CSV contains no scored hours")

    first_day, last_day = min(days), max(days)
    expected_dates = {
        first_day + timedelta(days=offset)
        for offset in range((last_day - first_day).days + 1)
    }
    if set(days) != expected_dates:
        raise ForecastComparisonError("benchmark CSV is missing one or more evaluation dates")

    for day, observed in days.items():
        expected = _expected_day_hours(day)
        if observed != expected:
            missing = sorted(set(expected) - set(observed))
            extra = sorted(set(observed) - set(expected))
            detail = f"missing {missing[0].isoformat()}" if missing else f"unexpected {extra[0].isoformat()}"
            raise ForecastComparisonError(
                f"evaluation_date {day} must have identical complete UTC-hour coverage ({detail})"
            )
    return scored


def _load_validated_history(path: Path) -> dict[datetime, tuple[Decimal, Decimal]]:
    manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ForecastComparisonError(f"cannot read combined-history manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("segments"), list) or not manifest["segments"]:
        raise ForecastComparisonError("paired history must be a combined_pairs output with a segments manifest")

    try:
        validated_csv, _ = combine([path])
    except (OSError, ValueError, TypeError, KeyError, csv.Error, UnicodeError) as exc:
        raise ForecastComparisonError(f"paired history failed validation: {exc}") from exc

    values: dict[datetime, tuple[Decimal, Decimal]] = {}
    try:
        reader = csv.DictReader(io.StringIO(validated_csv.decode("utf-8"), newline=""))
        if reader.fieldnames != PAIRED_FIELDS:
            raise ForecastComparisonError("validated paired history has an unexpected CSV schema")
        for row_number, row in enumerate(reader, start=2):
            instant = _parse_utc_hour(row["interval_start_utc"], f"paired history row {row_number}")
            actual, _ = _positive_finite_decimal(row["actual_mw"], f"paired history row {row_number} actual_mw")
            forecast, _ = _positive_finite_decimal(row["forecast_mw"], f"paired history row {row_number} forecast_mw")
            if instant in values:
                raise ForecastComparisonError(f"paired history contains duplicate UTC hour {instant.isoformat()}")
            values[instant] = (forecast, actual)
    except (UnicodeError, csv.Error) as exc:
        raise ForecastComparisonError(f"cannot parse validated paired history: {exc}") from exc
    return values


def previous_week_actual(timestamp: datetime, actual_history: dict[datetime, Decimal]) -> Decimal:
    """Return only the actual at exactly t-168h; never fall back to target data.

    This is a fixed 168-hour UTC lag. Around daylight-saving transitions it
    can differ by one local clock hour from a same-local-time previous-week
    baseline.
    """
    if timestamp.tzinfo is None or timestamp.utcoffset() != timedelta(0):
        raise ForecastComparisonError("seasonal-naive target timestamp must be UTC-aware")
    lag_timestamp = timestamp.astimezone(UTC) - WEEK
    if not lag_timestamp < timestamp.astimezone(UTC):
        raise ForecastComparisonError("seasonal-naive lag must precede its target")
    if lag_timestamp not in actual_history:
        raise ForecastComparisonError(
            f"paired history is missing previous-week actual for {timestamp.astimezone(UTC).isoformat()} "
            f"(expected {lag_timestamp.isoformat()})"
        )
    return actual_history[lag_timestamp]


def _metric_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    count = len(rows)
    if count == 0:
        raise ForecastComparisonError("cannot calculate metrics for an empty set")
    absolute_errors = [abs(row["forecast"] - row["actual"]) for row in rows]
    underforecast_cost = sum(max(row["actual"] - row["forecast"], 0.0) for row in rows)
    overforecast_cost = sum(max(row["forecast"] - row["actual"], 0.0) for row in rows)
    return {
        "hours": count,
        "mae_mw": sum(absolute_errors) / count,
        "rmse_mw": math.sqrt(sum(error * error for error in absolute_errors) / count),
        "underforecast_cost_mwh": underforecast_cost,
        "overforecast_cost_mwh": overforecast_cost,
        "weighted_cost_mwh": underforecast_cost + overforecast_cost,
        "actual_peak_mw": max(row["actual"] for row in rows),
        "forecast_peak_mw": max(row["forecast"] for row in rows),
    }


def score_forecasts(benchmark_path: Path, paired_history_path: Path) -> dict[str, Any]:
    """Validate both inputs and return paired metrics; no winner is selected."""
    benchmark_rows = _load_benchmark(benchmark_path)
    history = _load_validated_history(paired_history_path)
    actual_history = {instant: pair[1] for instant, pair in history.items()}

    methods: dict[str, list[dict[str, float]]] = {
        "chronos_median": [],
        "operator": [],
        "previous_week_seasonal_naive": [],
    }
    per_day_rows: dict[date, dict[str, list[dict[str, float]]]] = {}

    for row in benchmark_rows:
        instant: datetime = row["instant"]
        values: dict[str, float] = row["values"]
        decimals: dict[str, Decimal] = row["decimals"]
        if instant not in history:
            raise ForecastComparisonError(
                f"benchmark UTC hour {instant.isoformat()} is absent from validated paired history"
            )
        history_forecast, history_actual = history[instant]
        if decimals["operator_forecast_mw"] != history_forecast:
            raise ForecastComparisonError(
                f"operator forecast mismatch with validated paired history at {instant.isoformat()}"
            )
        if decimals["actual_mw"] != history_actual:
            raise ForecastComparisonError(
                f"actual mismatch with validated paired history at {instant.isoformat()}"
            )

        seasonal_decimal = previous_week_actual(instant, actual_history)
        forecasts = {
            "chronos_median": values["chronos_median_mw"],
            "operator": values["operator_forecast_mw"],
            "previous_week_seasonal_naive": float(seasonal_decimal),
        }
        actual = values["actual_mw"]
        day: date = row["date"]
        per_day_rows.setdefault(
            day,
            {method: [] for method in methods},
        )
        for method, forecast in forecasts.items():
            metric_row = {"forecast": forecast, "actual": actual}
            methods[method].append(metric_row)
            per_day_rows[day][method].append(metric_row)

    per_day: dict[str, Any] = {}
    day_peak_errors: dict[str, list[float]] = {method: [] for method in methods}
    for day, grouped in sorted(per_day_rows.items()):
        metrics = {method: _metric_summary(grouped[method]) for method in methods}
        for method, result in metrics.items():
            peak_error = abs(result["forecast_peak_mw"] - result["actual_peak_mw"])
            result["daily_peak_absolute_error_mw"] = peak_error
            day_peak_errors[method].append(peak_error)
        per_day[day.isoformat()] = {
            "hours": len(next(iter(grouped.values()))),
            "methods": metrics,
        }

    overall = {}
    for method in methods:
        metrics = _metric_summary(methods[method])
        peaks = day_peak_errors[method]
        metrics["mean_daily_peak_absolute_error_mw"] = sum(peaks) / len(peaks)
        metrics["max_daily_peak_absolute_error_mw"] = max(peaks)
        overall[method] = metrics

    return {
        "scored_hours": len(benchmark_rows),
        "evaluation_dates": list(per_day),
        "cost_policy": {
            "buffer_mw": 0,
            "underforecast_weight": 1,
            "overforecast_weight": 1,
            "cost_units": "MWh for one-hour intervals",
        },
        "seasonal_naive": {
            "method": "previous-week actual at exactly t minus 168 UTC hours",
            "source": "validated combined paired-history actual_mw",
            "dst_note": (
                "A fixed 168-hour UTC lag can differ by one local clock hour from "
                "same-local-time seasonality around daylight-saving transitions."
            ),
        },
        "overall": overall,
        "per_day": per_day,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_csv", type=Path, help="Chronos benchmark CSV")
    parser.add_argument("paired_history_csv", type=Path, help="validated combine_pairs output CSV")
    args = parser.parse_args(argv)
    try:
        report = score_forecasts(args.benchmark_csv, args.paired_history_csv)
    except (OSError, csv.Error, KeyError, TypeError, ValueError, UnicodeError) as exc:
        print(f"compare-forecasts: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
