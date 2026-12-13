from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from gridreserve.cli import main
from gridreserve.importer import (
    ImportValidationError,
    expected_utc_hours,
    pair_series,
    read_series_zip,
    write_pair,
)

UTC = timezone.utc
PACIFIC = ZoneInfo("America/Los_Angeles")
FIELDS = [
    "INTERVALSTARTTIME_GMT", "INTERVALENDTIME_GMT", "OPR_DT",
    "MARKET_RUN_ID", "TAC_AREA_NAME", "XML_DATA_ITEM", "MW",
]


def csv_bytes(role: str, starts: tuple[datetime, ...], *, values: tuple[str, ...] | None = None) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    item = "SYS_FCST_DA_MW" if role == "DAM" else "SYS_FCST_ACT_MW"
    for index, start in enumerate(starts):
        writer.writerow({
            "INTERVALSTARTTIME_GMT": start.isoformat().replace("+00:00", "-00:00"),
            "INTERVALENDTIME_GMT": (start + timedelta(hours=1)).isoformat().replace("+00:00", "-00:00"),
            "OPR_DT": start.astimezone(PACIFIC).date().isoformat(),
            "MARKET_RUN_ID": role,
            "TAC_AREA_NAME": "CA ISO-TAC",
            "XML_DATA_ITEM": item,
            "MW": values[index] if values else str(100 + index),
        })
    return stream.getvalue().encode()


def write_zip(path: Path, payload: bytes, member: str = "export.csv") -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, payload)


class ImporterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.starts = expected_utc_hours("2025-07-01", "2025-07-01")
        self.dam_zip = self.root / "dam.zip"
        self.actual_zip = self.root / "actual.zip"
        write_zip(self.dam_zip, csv_bytes("DAM", self.starts))
        write_zip(self.actual_zip, csv_bytes("ACTUAL", self.starts, values=tuple(str(101 + i) for i in range(24))))

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_reads_pairs_and_writes_hash_manifest(self) -> None:
        forecast = read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")
        actual = read_series_zip(self.actual_zip, "ACTUAL", "2025-07-01", "2025-07-01")
        paired = pair_series(forecast, actual)
        self.assertEqual(len(paired), 24)
        self.assertEqual(paired[0].error_mw, 1)
        output = self.root / "paired.csv"
        manifest_path = write_pair(paired, forecast, actual, output)
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["paired_row_count"], 24)
        self.assertEqual(manifest["sources"]["forecast"]["zip_sha256"], hashlib.sha256(self.dam_zip.read_bytes()).hexdigest())
        with output.open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 24)

    def test_cli_invokes_pair_import(self) -> None:
        output = self.root / "cli.csv"
        status = main([
            "pair", "--forecast", str(self.dam_zip), "--actual", str(self.actual_zip),
            "--start-date", "2025-07-01", "--end-date", "2025-07-01", "--output", str(output),
        ])
        self.assertEqual(status, 0)
        self.assertTrue(output.is_file())
        self.assertTrue(output.with_suffix(".csv.manifest.json").is_file())

    def test_spring_and_fall_dst_hours_are_retained(self) -> None:
        spring = expected_utc_hours("2025-03-09", "2025-03-09")
        fall = expected_utc_hours("2025-11-02", "2025-11-02")
        self.assertEqual(len(spring), 23)
        self.assertEqual(len(fall), 25)
        self.assertIn(datetime(2025, 11, 2, 8, tzinfo=UTC), fall)
        self.assertIn(datetime(2025, 11, 2, 9, tzinfo=UTC), fall)

    def test_pair_series_rejects_matching_incomplete_data(self) -> None:
        forecast = read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")
        actual = read_series_zip(self.actual_zip, "ACTUAL", "2025-07-01", "2025-07-01")
        missing_hour = self.starts[-1]
        forecast = replace(
            forecast,
            values={
                hour: value
                for hour, value in forecast.values.items()
                if hour != missing_hour
            },
        )
        actual = replace(
            actual,
            values={
                hour: value
                for hour, value in actual.values.items()
                if hour != missing_hour
            },
        )

        with self.assertRaisesRegex(
            ImportValidationError, "incomplete.*expected UTC hour"
        ):
            pair_series(forecast, actual)

    def test_pair_series_accepts_complete_dst_days(self) -> None:
        for operating_day, expected_count in (("2025-03-09", 23), ("2025-11-02", 25)):
            with self.subTest(operating_day=operating_day):
                hours = expected_utc_hours(operating_day, operating_day)
                forecast_path = self.root / f"dam-{operating_day}.zip"
                actual_path = self.root / f"actual-{operating_day}.zip"
                write_zip(forecast_path, csv_bytes("DAM", hours))
                write_zip(
                    actual_path,
                    csv_bytes(
                        "ACTUAL",
                        hours,
                        values=tuple(str(101 + i) for i in range(expected_count)),
                    ),
                )
                forecast = read_series_zip(
                    forecast_path, "DAM", operating_day, operating_day
                )
                actual = read_series_zip(
                    actual_path, "ACTUAL", operating_day, operating_day
                )

                self.assertEqual(len(pair_series(forecast, actual)), expected_count)

    def test_missing_hour_is_rejected(self) -> None:
        write_zip(self.dam_zip, csv_bytes("DAM", self.starts[:-1]))
        with self.assertRaisesRegex(ImportValidationError, "missing 1 expected UTC hour"):
            read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")

    def test_duplicate_hour_is_rejected(self) -> None:
        duplicate = self.starts + (self.starts[0],)
        write_zip(self.dam_zip, csv_bytes("DAM", duplicate))
        with self.assertRaisesRegex(ImportValidationError, "duplicate UTC interval"):
            read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")

    def test_invalid_mw_is_rejected(self) -> None:
        values = tuple("NaN" if index == 0 else str(100 + index) for index in range(24))
        write_zip(self.dam_zip, csv_bytes("DAM", self.starts, values=values))
        with self.assertRaisesRegex(ImportValidationError, "finite and positive"):
            read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")

    def test_invalid_archive_and_schema_are_rejected(self) -> None:
        self.dam_zip.write_bytes(b"not a zip")
        with self.assertRaisesRegex(ImportValidationError, "not a valid ZIP"):
            read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")
        write_zip(self.dam_zip, b"wrong,header\n1,2\n")
        with self.assertRaisesRegex(ImportValidationError, "missing required column"):
            read_series_zip(self.dam_zip, "DAM", "2025-07-01", "2025-07-01")


if __name__ == "__main__":
    unittest.main()
