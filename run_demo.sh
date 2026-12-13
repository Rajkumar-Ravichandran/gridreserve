#!/bin/sh
# Fetch cached public CAISO data, validate it, then replay a July 2025 sample.
set -eu

cd "$(dirname "$0")"
mkdir -p data/runs
run_dir=$(mktemp -d data/runs/gridreserve.XXXXXX)

python3 -B fetch_caiso.py 2025-05-17 2025-06-16
python3 -B fetch_caiso.py 2025-06-16 2025-07-01
python3 -B fetch_caiso.py 2025-07-01 2025-07-16

python3 -B -m gridreserve.cli pair \
  --forecast data/raw/SLD_FCST_DAM_2025-05-17_2025-06-16.zip \
  --actual data/raw/SLD_FCST_ACTUAL_2025-05-17_2025-06-16.zip \
  --start-date 2025-05-17 --end-date 2025-06-15 \
  --output "$run_dir/may_june.csv"
python3 -B -m gridreserve.cli pair \
  --forecast data/raw/SLD_FCST_DAM_2025-06-16_2025-07-01.zip \
  --actual data/raw/SLD_FCST_ACTUAL_2025-06-16_2025-07-01.zip \
  --start-date 2025-06-16 --end-date 2025-06-30 \
  --output "$run_dir/june.csv"
python3 -B -m gridreserve.cli pair \
  --forecast data/raw/SLD_FCST_DAM_2025-07-01_2025-07-16.zip \
  --actual data/raw/SLD_FCST_ACTUAL_2025-07-01_2025-07-16.zip \
  --start-date 2025-07-01 --end-date 2025-07-15 \
  --output "$run_dir/july.csv"

python3 -B combine_pairs.py "$run_dir/paired.csv" \
  "$run_dir/may_june.csv" "$run_dir/june.csv" "$run_dir/july.csv"
python3 -B score_replay.py "$run_dir/paired.csv" \
  --score-from 2025-07-01 --score-through 2025-07-15 \
  --decisions-csv "$run_dir/decisions.csv" > "$run_dir/summary.json"
python3 -B render_report.py "$run_dir/paired.csv" "$run_dir/report.html" \
  --score-from 2025-07-01 --score-through 2025-07-15

printf 'Summary: %s/summary.json\nDecisions: %s/decisions.csv\nReport: %s/report.html\n' \
  "$run_dir" "$run_dir" "$run_dir"
