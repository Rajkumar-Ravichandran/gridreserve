#!/bin/sh
# Fetch cached public CAISO data, validate it, then replay one 2025 sample.
set -eu

cd "$(dirname "$0")"
case "${1:-july}" in
  july)
    first_start=2025-05-17; first_end=2025-06-16; first_last=2025-06-15
    second_start=2025-06-16; second_end=2025-07-01; second_last=2025-06-30
    third_start=2025-07-01; third_end=2025-07-16; third_last=2025-07-15
    eval_start=2025-07-01; eval_end=2025-07-15
    ;;
  autumn)
    first_start=2025-09-10; first_end=2025-10-10; first_last=2025-10-09
    second_start=2025-10-10; second_end=2025-10-25; second_last=2025-10-24
    third_start=2025-10-25; third_end=2025-11-09; third_last=2025-11-08
    eval_start=2025-10-25; eval_end=2025-11-08
    ;;
  *)
    printf 'Usage: sh run_demo.sh [july|autumn]\n' >&2
    exit 2
    ;;
esac
mkdir -p data/runs
run_dir=$(mktemp -d data/runs/gridreserve.XXXXXX)

python3 -B fetch_caiso.py "$first_start" "$first_end"
python3 -B fetch_caiso.py "$second_start" "$second_end"
python3 -B fetch_caiso.py "$third_start" "$third_end"

python3 -B -m gridreserve.cli pair \
  --forecast "data/raw/SLD_FCST_DAM_${first_start}_${first_end}.zip" \
  --actual "data/raw/SLD_FCST_ACTUAL_${first_start}_${first_end}.zip" \
  --start-date "$first_start" --end-date "$first_last" \
  --output "$run_dir/first.csv"
python3 -B -m gridreserve.cli pair \
  --forecast "data/raw/SLD_FCST_DAM_${second_start}_${second_end}.zip" \
  --actual "data/raw/SLD_FCST_ACTUAL_${second_start}_${second_end}.zip" \
  --start-date "$second_start" --end-date "$second_last" \
  --output "$run_dir/second.csv"
python3 -B -m gridreserve.cli pair \
  --forecast "data/raw/SLD_FCST_DAM_${third_start}_${third_end}.zip" \
  --actual "data/raw/SLD_FCST_ACTUAL_${third_start}_${third_end}.zip" \
  --start-date "$third_start" --end-date "$third_last" \
  --output "$run_dir/third.csv"

python3 -B combine_pairs.py "$run_dir/paired.csv" \
  "$run_dir/first.csv" "$run_dir/second.csv" "$run_dir/third.csv"
python3 -B score_replay.py "$run_dir/paired.csv" \
  --score-from "$eval_start" --score-through "$eval_end" \
  --decisions-csv "$run_dir/decisions.csv" > "$run_dir/summary.json"
python3 -B render_report.py "$run_dir/paired.csv" "$run_dir/report.html" \
  --score-from "$eval_start" --score-through "$eval_end"

printf 'Summary: %s/summary.json\nDecisions: %s/decisions.csv\nReport: %s/report.html\n' \
  "$run_dir" "$run_dir" "$run_dir"
