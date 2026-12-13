"""Score a CSV of aligned CAISO forecasts and actuals."""

import argparse
import csv
from datetime import date, datetime
import json
import math
from pathlib import Path
import sys

from decision import BufferPolicy
from lineage import verify_paired_csv
from replay import Hour, PACIFIC, replay


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_csv", type=Path)
    parser.add_argument("--time-column", default="interval_start_utc")
    parser.add_argument("--forecast-column", default="forecast_mw")
    parser.add_argument("--actual-column", default="actual_mw")
    parser.add_argument("--shortage-cost", type=float, default=9)
    parser.add_argument("--surplus-cost", type=float, default=1)
    parser.add_argument("--history-days", type=int, default=56)
    parser.add_argument("--minimum-samples", type=int, default=7)
    parser.add_argument("--score-from", type=date.fromisoformat,
                        help="first Pacific date to include in reported results")
    parser.add_argument("--score-through", type=date.fromisoformat,
                        help="last Pacific date to include in reported results")
    parser.add_argument("--decisions-csv", type=Path, help="Write one row per scored hour")
    args = parser.parse_args()
    try:
        input_sha256, manifest_verified = verify_paired_csv(args.paired_csv)
        with args.paired_csv.open(newline="", encoding="utf-8") as stream:
            rows = csv.DictReader(stream)
            hours = [
                Hour(datetime.fromisoformat(row[args.time_column]),
                     float(row[args.forecast_column]), float(row[args.actual_column]))
                for row in rows
            ]
        if any(not math.isfinite(hour.error_mw) for hour in hours):
            raise ValueError("paired demand values must be finite")
        policy = BufferPolicy(args.shortage_cost, args.surplus_cost)
        if args.score_from and args.score_through and args.score_from > args.score_through:
            raise ValueError("score-from must be on or before score-through")
        all_scored = replay(
            hours, policy,
            history_days=args.history_days,
            minimum_samples=args.minimum_samples,
        )
        scored = [row for row in all_scored if
                  (args.score_from is None or row.hour.start.astimezone(PACIFIC).date() >= args.score_from)
                  and (args.score_through is None or row.hour.start.astimezone(PACIFIC).date() <= args.score_through)]
        if args.decisions_csv and scored:
            if args.decisions_csv.resolve() == args.paired_csv.resolve():
                raise ValueError("decisions CSV must differ from paired input")
            with args.decisions_csv.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow((
                    "interval_start", "forecast_mw", "actual_mw", "buffer_mw",
                    "baseline_loss", "buffered_loss",
                ))
                for result in scored:
                    hour = result.hour
                    writer.writerow((
                        hour.start.isoformat(), hour.forecast_mw, hour.actual_mw,
                        result.buffer_mw, result.baseline_loss, result.policy_loss,
                    ))
    except (OSError, csv.Error, KeyError, TypeError, ValueError) as error:
        print(f"Cannot replay: {error}", file=sys.stderr)
        return 1

    report = {
        "scored_hours": len(scored),
        "input_sha256": input_sha256,
        "input_manifest_verified": manifest_verified,
        "excluded_warmup_hours": len(hours) - len(all_scored),
        "excluded_outside_window_hours": len(all_scored) - len(scored),
        "score_from": args.score_from.isoformat() if args.score_from else None,
        "score_through": args.score_through.isoformat() if args.score_through else None,
        "shortage_cost": policy.shortage_cost,
        "surplus_cost": policy.surplus_cost,
        "history_days": args.history_days,
        "minimum_samples": args.minimum_samples,
        "loss_units": "illustrative cost-weighted MWh",
        "mean_signed_error_mw": (
            sum(row.hour.error_mw for row in scored) / len(scored) if scored else None
        ),
        "mean_absolute_error_mw": (
            sum(abs(row.hour.error_mw) for row in scored) / len(scored) if scored else None
        ),
        "baseline_loss": sum(row.baseline_loss for row in scored) if scored else None,
        "buffered_loss": sum(row.policy_loss for row in scored) if scored else None,
        "mean_buffer_mw": (
            sum(row.buffer_mw for row in scored) / len(scored) if scored else None
        ),
        "baseline_shortfall_mwh": (
            sum(max(row.hour.error_mw, 0) for row in scored) if scored else None
        ),
        "buffered_shortfall_mwh": (
            sum(max(row.hour.error_mw - row.buffer_mw, 0) for row in scored)
            if scored else None
        ),
        "baseline_shortfall_hours": (
            sum(row.hour.error_mw > 0 for row in scored) if scored else None
        ),
        "buffered_shortfall_hours": (
            sum(row.hour.error_mw > row.buffer_mw for row in scored) if scored else None
        ),
    }
    print(json.dumps(report, indent=2))
    return 0 if scored else 1


if __name__ == "__main__":
    raise SystemExit(main())
