"""Join contiguous validated paired CSV segments and preserve lineage."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import sys


FIELDS = ["interval_start_utc", "forecast_mw", "actual_mw", "error_mw"]


def combine(paths: list[Path]) -> tuple[bytes, dict]:
    if not paths:
        raise ValueError("at least one paired CSV is required")
    segments = []
    all_rows = []
    previous = None
    for path in paths:
        data = path.read_bytes()
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        manifest_data = manifest_path.read_bytes()
        manifest = json.loads(manifest_data)
        digest = hashlib.sha256(data).hexdigest()
        if manifest.get("paired_csv_sha256") != digest:
            raise ValueError(f"paired CSV hash differs from manifest: {path}")
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        if reader.fieldnames != FIELDS:
            raise ValueError(f"unexpected paired CSV schema: {path}")
        count = 0
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"malformed CSV row: {path}")
            instant = datetime.fromisoformat(row["interval_start_utc"].replace("Z", "+00:00"))
            if instant.tzinfo is None or instant.utcoffset() != timedelta(0):
                raise ValueError(f"timestamp is not UTC: {path}")
            if instant.minute or instant.second or instant.microsecond:
                raise ValueError(f"timestamp is not an exact UTC hour: {path}")
            instant = instant.astimezone(timezone.utc)
            if previous is not None and instant != previous + timedelta(hours=1):
                raise ValueError(f"segments contain a gap, duplicate, or out-of-order hour at {instant}")
            try:
                forecast = Decimal(row["forecast_mw"])
                actual = Decimal(row["actual_mw"])
                error = Decimal(row["error_mw"])
            except InvalidOperation as exc:
                raise ValueError(f"non-numeric paired demand: {path}") from exc
            if any(not value.is_finite() for value in (forecast, actual, error)):
                raise ValueError(f"non-finite paired demand: {path}")
            if forecast <= 0 or actual <= 0 or error != actual - forecast:
                raise ValueError(f"invalid paired demand or error: {path}")
            all_rows.append(row)
            previous = instant
            count += 1
        if count != manifest.get("paired_row_count"):
            raise ValueError(f"paired row count differs from manifest: {path}")
        segments.append({
            "csv": path.name,
            "csv_sha256": digest,
            "manifest": manifest_path.name,
            "manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
            "start_date": manifest.get("start_date"),
            "end_date": manifest.get("end_date"),
            "hours": count,
        })
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(all_rows)
    payload = output.getvalue().encode("utf-8")
    result = {
        "schema_version": 1,
        "paired_row_count": len(all_rows),
        "paired_csv_sha256": hashlib.sha256(payload).hexdigest(),
        "segments": segments,
    }
    return payload, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("segments", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        output = args.output_csv
        manifest = output.with_suffix(output.suffix + ".manifest.json")
        if output.resolve() in {path.resolve() for path in args.segments}:
            raise ValueError("output must differ from input segments")
        if output.exists() or manifest.exists():
            raise FileExistsError("output CSV or manifest already exists")
        payload, lineage = combine(args.segments)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(payload)
        manifest.write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, csv.Error, UnicodeError) as error:
        print(f"Cannot combine paired data: {error}", file=sys.stderr)
        return 1
    print(f"Joined {lineage['paired_row_count']} contiguous hours -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
