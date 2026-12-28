"""Score a CSV of aligned CAISO forecasts and actuals."""

import argparse
import csv
from dataclasses import asdict
from datetime import date, datetime
import json
import math
from pathlib import Path
import sys

from decision import BufferPolicy
from constrained_replay import replay_constrained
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
    parser.add_argument(
        "--buffer-mode",
        choices=("independent-quantile", "constrained-empirical-lp"),
        default="independent-quantile",
        help="fit independent hourly quantiles or a capacity-constrained empirical-loss profile",
    )
    parser.add_argument("--max-buffer-mw", type=float)
    parser.add_argument("--ramp-limit-mw", type=float)
    parser.add_argument("--daily-capacity-mwh", type=float)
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
        constraint_values = (
            args.max_buffer_mw,
            args.ramp_limit_mw,
            args.daily_capacity_mwh,
        )
        if args.buffer_mode == "constrained-empirical-lp":
            if any(value is None for value in constraint_values):
                raise ValueError(
                    "constrained-empirical-lp requires --max-buffer-mw, "
                    "--ramp-limit-mw, and --daily-capacity-mwh"
                )
            fitted = replay_constrained(
                hours,
                policy,
                history_days=args.history_days,
                minimum_samples=args.minimum_samples,
                max_buffer_mw=args.max_buffer_mw,
                ramp_limit_mw=args.ramp_limit_mw,
                daily_capacity_mwh=args.daily_capacity_mwh,
            )
            all_scored = list(fitted.scored_hours)
            all_diagnostics = list(fitted.diagnostics)
            quantile_all_scored = replay(
                hours,
                policy,
                history_days=args.history_days,
                minimum_samples=args.minimum_samples,
            )
        else:
            if any(value is not None for value in constraint_values):
                raise ValueError(
                    "buffer constraints require --buffer-mode constrained-empirical-lp"
                )
            all_scored = replay(
                hours, policy,
                history_days=args.history_days,
                minimum_samples=args.minimum_samples,
            )
            quantile_all_scored = all_scored
            all_diagnostics = []
        if [row.hour.start for row in quantile_all_scored] != [
            row.hour.start for row in all_scored
        ]:
            raise ValueError("buffer modes produced different scored hours")
        if args.score_from and args.score_through and args.score_from > args.score_through:
            raise ValueError("score-from must be on or before score-through")
        scored = [row for row in all_scored if
                  (args.score_from is None or row.hour.start.astimezone(PACIFIC).date() >= args.score_from)
                  and (args.score_through is None or row.hour.start.astimezone(PACIFIC).date() <= args.score_through)]
        quantile_scored = [row for row in quantile_all_scored if
                           (args.score_from is None or row.hour.start.astimezone(PACIFIC).date() >= args.score_from)
                           and (args.score_through is None or row.hour.start.astimezone(PACIFIC).date() <= args.score_through)]
        if args.decisions_csv and scored:
            if args.decisions_csv.resolve() == args.paired_csv.resolve():
                raise ValueError("decisions CSV must differ from paired input")
            with args.decisions_csv.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow((
                    "interval_start", "forecast_mw", "actual_mw", "buffer_mw",
                    "baseline_loss", "buffered_loss", "training_sample_count",
                    "pooled_fallback",
                ))
                diagnostic_by_timestamp = {}
                scored_by_date: dict[date, list] = {}
                for row in all_scored:
                    local_date = row.hour.start.astimezone(PACIFIC).date()
                    scored_by_date.setdefault(local_date, []).append(row)
                for diagnostic in all_diagnostics:
                    day_rows = scored_by_date.get(diagnostic.target_date, [])
                    if len(day_rows) != len(diagnostic.sample_counts):
                        raise ValueError(
                            f"fit diagnostics do not match scored intervals for {diagnostic.target_date}"
                        )
                    for row, sample_count, pooled_fallback in zip(
                        day_rows,
                        diagnostic.sample_counts,
                        diagnostic.pooled_fallback,
                        strict=True,
                    ):
                        diagnostic_by_timestamp[row.hour.start] = (
                            sample_count, pooled_fallback
                        )
                for result in scored:
                    hour = result.hour
                    sample_count, fallback = diagnostic_by_timestamp.get(
                        hour.start, (None, None)
                    )
                    writer.writerow((
                        hour.start.isoformat(), hour.forecast_mw, hour.actual_mw,
                        result.buffer_mw, result.baseline_loss, result.policy_loss,
                        sample_count, fallback,
                    ))
    except (OSError, csv.Error, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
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
        "buffer_mode": args.buffer_mode,
        "optimization_parameters": (
            {
                "solver": "OR-Tools GLOP",
                "max_buffer_mw": args.max_buffer_mw,
                "ramp_limit_mw_per_hour": args.ramp_limit_mw,
                "daily_capacity_mwh": args.daily_capacity_mwh,
                "ramp_boundary": "adjacent UTC intervals within each Pacific date; no cross-date ramp constraint",
            }
            if args.buffer_mode == "constrained-empirical-lp"
            else None
        ),
        "profile_diagnostics": [
            {
                **asdict(item),
                "target_date": item.target_date.isoformat(),
                "training_cutoff_date": item.training_cutoff_date.isoformat(),
                "training_start_date": item.training_start_date.isoformat(),
                "training_end_date": item.training_end_date.isoformat(),
            }
            for item in all_diagnostics
            if args.score_from is None
            or item.target_date >= args.score_from
            if args.score_through is None
            or item.target_date <= args.score_through
        ],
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
        "independent_quantile_loss": (
            sum(row.policy_loss for row in quantile_scored) if quantile_scored else None
        ),
        "constrained_loss_difference_vs_independent_quantile": (
            sum(row.policy_loss for row in scored)
            - sum(row.policy_loss for row in quantile_scored)
            if args.buffer_mode == "constrained-empirical-lp" and scored and quantile_scored
            else None
        ),
        "independent_quantile_mean_buffer_mw": (
            sum(row.buffer_mw for row in quantile_scored) / len(quantile_scored)
            if quantile_scored else None
        ),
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
