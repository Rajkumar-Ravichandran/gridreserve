"""The report preserves both fall-clock hours and produces an offline page."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from zoneinfo import ZoneInfo

from render_report import build_payload, render


class ReportTests(unittest.TestCase):
    def test_fall_clock_repeat_is_visible_as_two_distinct_hours(self):
        pacific = ZoneInfo("America/Los_Angeles")
        start = datetime(2025, 10, 25, 7, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("interval_start_utc", "forecast_mw", "actual_mw"))
                for index in range(11 * 25):
                    instant = start + timedelta(hours=index)
                    if instant.astimezone(pacific).date().isoformat() > "2025-11-03":
                        break
                    writer.writerow((instant.isoformat(), 100, 105))
            payload = build_payload(path, minimum_samples=2)

        repeated = [row for row in payload["rows"] if row["day"] == "2025-11-02"]
        self.assertEqual(len(repeated), 25)
        self.assertEqual(
            [row["hour"] for row in repeated if row["hour"].startswith("01:00")],
            ["01:00 PDT", "01:00 PST"],
        )
        page = render(payload)
        self.assertIn('<select id="day">', page)
        self.assertIn('"day":"2025-11-02"', page)

    def test_evaluation_window_only_changes_reported_rows(self):
        start = datetime(2025, 7, 1, 7, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paired.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("interval_start_utc", "forecast_mw", "actual_mw"))
                for index in range(10 * 24):
                    writer.writerow(((start + timedelta(hours=index)).isoformat(), 100, 103))
            full = build_payload(path, minimum_samples=2)
            chosen = build_payload(path, minimum_samples=2,
                                   score_from=datetime(2025, 7, 9).date(),
                                   score_through=datetime(2025, 7, 9).date())
        self.assertEqual(chosen["warmup_hours"], full["warmup_hours"])
        self.assertEqual(len(chosen["rows"]), 24)
        self.assertEqual({row["day"] for row in chosen["rows"]}, {"2025-07-09"})
        self.assertEqual(chosen["outside_window_hours"], len(full["rows"]) - 24)


if __name__ == "__main__":
    unittest.main()
