"""Synthetic tests for strict, paired Chronos forecast scoring."""

from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from zoneinfo import ZoneInfo

from compare_forecasts import (
    BENCHMARK_FIELDS,
    ForecastComparisonError,
    previous_week_actual,
    score_forecasts,
)

UTC = timezone.utc
PACIFIC = ZoneInfo("America/Los_Angeles")
PAIRED_FIELDS = ["interval_start_utc", "forecast_mw", "actual_mw", "error_mw"]


def evaluation_hours(day: date) -> list[datetime]:
    start = datetime.combine(day, time.min, tzinfo=PACIFIC).astimezone(UTC)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=PACIFIC).astimezone(UTC)
    hours = []
    while start < end:
        hours.append(start)
        start += timedelta(hours=1)
    return hours


def write_benchmark(path: Path, rows: list[dict[str, str]]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=BENCHMARK_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(stream.getvalue(), encoding="utf-8", newline="")


def write_history(
    path: Path,
    target_rows: list[dict[str, str]],
    *,
    history_start: datetime | None = None,
) -> None:
    target_by_time = {
        datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00")).astimezone(UTC): row
        for row in target_rows
    }
    target_start = min(target_by_time)
    target_end = max(target_by_time)
    start = history_start or target_start - timedelta(days=7)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=PAIRED_FIELDS, lineterminator="\n")
    writer.writeheader()
    current = start
    index = 0
    while current <= target_end:
        target = target_by_time.get(current)
        if target is not None:
            forecast = target["operator_forecast_mw"]
            actual = target["actual_mw"]
        elif current + timedelta(days=7) in target_by_time:
            target_index = (current + timedelta(days=7) - target_start) // timedelta(hours=1)
            actual = str(95 + target_index)
            forecast = str(float(actual) + 1)
        else:
            actual = str(60 + index % 24)
            forecast = str(float(actual) + 1)
        writer.writerow(
            {
                "interval_start_utc": current.isoformat().replace("+00:00", "Z"),
                "forecast_mw": forecast,
                "actual_mw": actual,
                "error_mw": str(float(actual) - float(forecast)),
            }
        )
        current += timedelta(hours=1)
        index += 1

    payload = stream.getvalue().encode("utf-8")
    path.write_bytes(payload)
    manifest = {
        "paired_csv_sha256": hashlib.sha256(payload).hexdigest(),
        "paired_row_count": index,
        "segments": [{"csv": "synthetic-segment.csv"}],
    }
    path.with_suffix(path.suffix + ".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def fixture_rows(day: date = date(2025, 1, 15)) -> list[dict[str, str]]:
    rows = []
    for index, instant in enumerate(evaluation_hours(day)):
        rows.append(
            {
                "evaluation_date": day.isoformat(),
                "interval_start_utc": instant.isoformat().replace("+00:00", "Z"),
                "chronos_median_mw": str(102 + index),
                "operator_forecast_mw": str(110 + index),
                "actual_mw": str(100 + index),
            }
        )
    return rows


class CompareForecastTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.benchmark = self.root / "chronos.csv"
        self.history = self.root / "paired.csv"
        self.rows = fixture_rows()
        write_benchmark(self.benchmark, self.rows)
        write_history(self.history, self.rows)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_scores_paired_methods_overall_and_per_day_without_selecting_winner(self) -> None:
        report = score_forecasts(self.benchmark, self.history)

        self.assertEqual(report["scored_hours"], 24)
        self.assertEqual(report["evaluation_dates"], ["2025-01-15"])
        self.assertEqual(report["cost_policy"]["buffer_mw"], 0)
        self.assertEqual(report["cost_policy"]["underforecast_weight"], 1)
        self.assertEqual(report["cost_policy"]["overforecast_weight"], 1)
        self.assertEqual(report["overall"]["chronos_median"]["mae_mw"], 2)
        self.assertEqual(report["overall"]["chronos_median"]["rmse_mw"], 2)
        self.assertEqual(report["overall"]["chronos_median"]["weighted_cost_mwh"], 48)
        self.assertEqual(report["overall"]["operator"]["mae_mw"], 10)
        self.assertEqual(report["overall"]["previous_week_seasonal_naive"]["mae_mw"], 5)
        self.assertNotIn(
            "daily_peak_absolute_error_mw",
            report["overall"]["chronos_median"],
        )
        self.assertEqual(
            report["overall"]["chronos_median"]["mean_daily_peak_absolute_error_mw"],
            2,
        )
        self.assertEqual(
            report["overall"]["chronos_median"]["max_daily_peak_absolute_error_mw"],
            2,
        )
        self.assertEqual(
            report["per_day"]["2025-01-15"]["methods"]["chronos_median"][
                "daily_peak_absolute_error_mw"
            ],
            2,
        )
        self.assertIn("daylight-saving", report["seasonal_naive"]["dst_note"])
        self.assertNotIn("winner", report)

    def test_seasonal_naive_reads_exactly_t_minus_168_hours(self) -> None:
        target = datetime(2025, 1, 15, 8, tzinfo=UTC)
        actuals = {
            target - timedelta(days=7): 95,
            target: 100,
            target + timedelta(hours=1): 999_999,
        }

        self.assertEqual(previous_week_actual(target, actuals), 95)

    def test_rejects_missing_or_duplicate_utc_hours(self) -> None:
        missing = self.rows[:-1]
        write_benchmark(self.benchmark, missing)
        with self.assertRaisesRegex(ForecastComparisonError, "complete UTC-hour coverage"):
            score_forecasts(self.benchmark, self.history)

        duplicate = self.rows + [self.rows[0]]
        write_benchmark(self.benchmark, duplicate)
        with self.assertRaisesRegex(ForecastComparisonError, "duplicate UTC hour"):
            score_forecasts(self.benchmark, self.history)

    def test_rejects_benchmark_operator_or_actual_mismatch_to_validated_history(self) -> None:
        changed = [dict(row) for row in self.rows]
        changed[0]["operator_forecast_mw"] = "111"
        write_benchmark(self.benchmark, changed)
        with self.assertRaisesRegex(ForecastComparisonError, "operator forecast mismatch"):
            score_forecasts(self.benchmark, self.history)

        changed[0]["operator_forecast_mw"] = self.rows[0]["operator_forecast_mw"]
        changed[0]["actual_mw"] = "101"
        write_benchmark(self.benchmark, changed)
        with self.assertRaisesRegex(ForecastComparisonError, "actual mismatch"):
            score_forecasts(self.benchmark, self.history)

    def test_rejects_missing_previous_week_history_hour(self) -> None:
        target_start = evaluation_hours(date(2025, 1, 15))[0]
        write_history(self.history, self.rows, history_start=target_start - timedelta(days=7) + timedelta(hours=1))
        with self.assertRaisesRegex(ForecastComparisonError, "missing previous-week actual"):
            score_forecasts(self.benchmark, self.history)

    def test_rejects_nonpositive_or_nonfinite_benchmark_values(self) -> None:
        for invalid in ("0", "-1", "NaN", "Infinity"):
            with self.subTest(value=invalid):
                changed = [dict(row) for row in self.rows]
                changed[0]["chronos_median_mw"] = invalid
                write_benchmark(self.benchmark, changed)
                with self.assertRaisesRegex(ForecastComparisonError, "positive finite"):
                    score_forecasts(self.benchmark, self.history)

    def test_rejects_bad_history_manifest_hash(self) -> None:
        self.history.write_bytes(self.history.read_bytes().replace(b"100", b"101", 1))
        with self.assertRaisesRegex(ForecastComparisonError, "failed validation.*hash differs"):
            score_forecasts(self.benchmark, self.history)


if __name__ == "__main__":
    unittest.main()
