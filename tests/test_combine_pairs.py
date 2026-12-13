"""Combining cached ranges must reject tampering and hour gaps."""

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from combine_pairs import combine


class CombineTests(unittest.TestCase):
    def make_segment(self, directory: Path, name: str, starts: list[datetime]) -> Path:
        path = directory / name
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("interval_start_utc", "forecast_mw", "actual_mw", "error_mw"))
        for instant in starts:
            writer.writerow((instant.isoformat(), "100", "103", "3"))
        data = stream.getvalue().encode()
        path.write_bytes(data)
        path.with_suffix(path.suffix + ".manifest.json").write_text(json.dumps({
            "paired_csv_sha256": hashlib.sha256(data).hexdigest(),
            "paired_row_count": len(starts),
            "start_date": starts[0].date().isoformat(),
            "end_date": starts[-1].date().isoformat(),
        }))
        return path

    def test_contiguous_segments_and_tamper_detection(self):
        start = datetime(2025, 7, 1, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.make_segment(root, "first.csv", [start, start + timedelta(hours=1)])
            second = self.make_segment(root, "second.csv", [start + timedelta(hours=2)])
            data, lineage = combine([first, second])
            self.assertEqual(lineage["paired_row_count"], 3)
            self.assertEqual(len(data.decode().splitlines()), 4)
            second.write_bytes(second.read_bytes().replace(b"103", b"999"))
            with self.assertRaisesRegex(ValueError, "hash differs"):
                combine([first, second])

    def test_gap_is_rejected_even_when_each_segment_manifest_matches(self):
        start = datetime(2025, 7, 1, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.make_segment(root, "first.csv", [start])
            second = self.make_segment(root, "second.csv", [start + timedelta(hours=2)])
            with self.assertRaisesRegex(ValueError, "gap, duplicate, or out-of-order"):
                combine([first, second])


if __name__ == "__main__":
    unittest.main()
