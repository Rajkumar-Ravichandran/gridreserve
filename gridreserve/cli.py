"""Command-line interface for validating and pairing CAISO ZIP exports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .importer import ImportValidationError, pair_series, read_series_zip, write_pair


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gridreserve")
    commands = parser.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("pair", help="validate and pair DAM and ACTUAL ZIP inputs")
    pair.add_argument("--forecast", required=True, type=Path, help="DAM SLD_FCST ZIP")
    pair.add_argument("--actual", required=True, type=Path, help="ACTUAL SLD_FCST ZIP")
    pair.add_argument("--start-date", required=True, help="inclusive Pacific date (YYYY-MM-DD)")
    pair.add_argument("--end-date", required=True, help="inclusive Pacific date (YYYY-MM-DD)")
    pair.add_argument("--output", required=True, type=Path, help="paired CSV output path")
    pair.add_argument("--manifest", type=Path, help="optional JSON lineage sidecar path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        forecast = read_series_zip(args.forecast, "DAM", args.start_date, args.end_date)
        actual = read_series_zip(args.actual, "ACTUAL", args.start_date, args.end_date)
        paired = pair_series(forecast, actual)
        manifest = write_pair(paired, forecast, actual, args.output, args.manifest)
    except ImportValidationError as exc:
        print(f"gridreserve: {exc}", file=sys.stderr)
        return 2
    print(f"Paired {len(paired)} UTC hours -> {args.output}")
    print(f"Source manifest -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
