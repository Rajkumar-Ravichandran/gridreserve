"""Download CAISO OASIS hourly demand ZIPs to a local cache."""

import argparse
from datetime import date, datetime, time, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlencode
import zipfile
from zoneinfo import ZoneInfo


ENDPOINT = "https://oasis.caiso.com/oasisapi/SingleZip"
PACIFIC = ZoneInfo("America/Los_Angeles")


def query_url(start: date, end: date, market: str) -> str:
    if market not in {"DAM", "ACTUAL"}:
        raise ValueError("market must be DAM or ACTUAL")
    days = (end - start).days
    if not 1 <= days <= 30:
        raise ValueError("date range must contain 1 to 30 days (end exclusive)")

    def stamp(day: date) -> str:
        utc = datetime.combine(day, time.min, PACIFIC).astimezone(timezone.utc)
        return utc.strftime("%Y%m%dT%H:%M-0000")

    parameters = {
        "queryname": "SLD_FCST",
        "market_run_id": market,
        "resultformat": "6",
        "startdatetime": stamp(start),
        "enddatetime": stamp(end),
        "version": "1",
    }
    return ENDPOINT + "?" + urlencode(parameters)


def fetch(url: str) -> bytes:
    """Use the system curl trust store; never bypass certificate validation."""
    result = subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error",
         "--retry", "3", "--retry-all-errors", "--retry-delay", "5",
         "--max-time", "90", "--user-agent", "GridReserve/0.1 research replay",
         url],
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise OSError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def cache_one(start: date, end: date, market: str, cache: Path) -> Path:
    url = query_url(start, end, market)
    path = cache / f"SLD_FCST_{market}_{start}_{end}.zip"
    if path.exists():
        if not zipfile.is_zipfile(path):
            raise ValueError(f"cached file is not a ZIP: {path}")
        return path
    data = fetch(url)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_bytes(data)
    if not zipfile.is_zipfile(temporary):
        temporary.unlink()
        raise ValueError(f"CAISO returned non-ZIP data for {market}; inspect request and retry")
    temporary.replace(path)
    manifest = {
        "url": url,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
    }
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat, help="first Pacific operating date")
    parser.add_argument("end", type=date.fromisoformat, help="end date, exclusive")
    parser.add_argument("--cache", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    try:
        for market in ("DAM", "ACTUAL"):
            print(cache_one(args.start, args.end, market, args.cache))
    except (ValueError, OSError) as error:
        print(f"Cannot download CAISO data: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
