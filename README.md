# GridReserve

GridReserve replays a planning choice against [California ISO OASIS demand forecasts](https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf#page=2): how much *demand-error buffer* would have covered misses in the published day-ahead forecast under different shortage and surplus penalties? It gives an inspectable daily report, UTC-aligned decisions and source hashes. It does **not** estimate actual operating reserve requirements or market charges.

The default comparison is the published forecast with zero extra buffer versus a rolling quantile buffer. An optional OR-Tools linear program allocates a limited daily buffer across hours, with per-hour capacity and ramp limits. It uses only trailing errors to fit each day's profile. [Chronos-3 Tiny](https://huggingface.co/amazon/chronos-3-tiny) is an optional benchmark under development. The project does not need an API key or a hosted service.

## Run

Requirements: Python 3.12+ and system `curl` with valid HTTPS certificates. From this directory:

```sh
sh run_demo.sh
# Optional autumn sample, including the 25-hour clock-change day:
sh run_demo.sh autumn
```

The default command fetches three public OASIS DAM and ACTUAL ZIP pairs, validates and joins them, scores July 1–15, 2025 using trailing history that starts on May 17, and prints paths for `summary.json`, `decisions.csv` and the standalone `report.html`. The autumn command scores October 25–November 8 with trailing history from September 10 and includes the 25-hour November 2. Open each report locally in a browser. On later runs the downloader reuses ignored local ZIPs; each report goes into a new ignored `data/runs/` directory.

To run the offline validation tests:

```sh
python3 -B -m unittest discover -s tests -v
```

Install the optional solver in a virtual environment to use the constrained profile:

```sh
python3 -m pip install -e '.[optimization]'
python3 score_replay.py data/paired.csv \
  --buffer-mode constrained-empirical-lp \
  --shortage-cost 9 --surplus-cost 1 \
  --max-buffer-mw 1000 --ramp-limit-mw 250 --daily-capacity-mwh 12000 \
  --decisions-csv data/constrained-decisions.csv
python3 render_report.py data/paired.csv data/constrained-report.html \
  --buffer-mode constrained-empirical-lp \
  --max-buffer-mw 1000 --ramp-limit-mw 250 --daily-capacity-mwh 12000
```

The constraint values above are an example scenario. They are not CAISO settings or operating recommendations. The report keeps the independent quantile mode as the default.

## Data contract

- Source: CAISO OASIS `SLD_FCST`, `market_run_id=DAM` and `ACTUAL`, `TAC_AREA_NAME=CA ISO-TAC`.
- Series: `SYS_FCST_DA_MW` and `SYS_FCST_ACT_MW`, paired on `INTERVALSTARTTIME_GMT`. The [CAISO interface specification](https://www.caiso.com/documents/oasis-interfacespecification_v5_1_1clean_fall2017release.pdf#page=28) defines the first as a day-ahead hourly demand forecast and the second as hourly actual demand.
- Every paired interval is exactly one UTC hour. The importer rejects missing, duplicated, nonfinite or misaligned records, and retains both hours when the Pacific clock repeats in autumn.
- Each paired CSV has a sidecar manifest with ZIP, CSV-member and output SHA-256 hashes. The combiner checks output hashes and uninterrupted hourly continuity.
- Raw archives, manifests, generated reports, and model weights live under ignored `data/` or `.venv/`; they are not committed.

## Replay method and limits

For each hour, let `e = actual MW − day-ahead forecast MW` and `b ≥ 0` be the extra demand buffer in MW. The illustrative hourly loss is `shortage_cost × max(e − b, 0) + surplus_cost × max(b − e, 0)`. The trailing empirical quantile at `shortage_cost / (shortage_cost + surplus_cost)` minimizes this loss on the training errors. The report lets you switch between 1:1, 4:1 and 9:1 ratios. Aggregated loss is in illustrative weighted MWh, **not dollars**.

Training uses up to 56 prior Pacific operating days and omits the immediately preceding day. It prefers errors from the same local clock hour; a pooled fallback is used until seven same-hour observations are available. July scores are computed only after the July day being scored is reached. Warmup and hours outside the selected evaluation window are reported separately. The report shows individual shortfalls and costs, so one date can be checked by hand.

### Optional constrained empirical-loss profile

The constrained mode uses [Google OR-Tools](https://developers.google.com/optimization) and its GLOP linear solver. For each scored Pacific date, it chooses one nonnegative buffer per observed UTC interval. It minimizes the mean historical asymmetric loss for that local clock hour, or the pooled history when the same-hour sample is too small. The model applies a per-interval buffer cap, a maximum change per elapsed UTC hour between adjacent intervals, and a daily sum-of-buffers budget in MW-hours. It does not apply a ramp constraint between Pacific dates. The report shows the solver status, training window, sample count, fallback use, capacity use, and profile limits.

The model fits each day from eligible prior errors, then scores that profile against the target day's actual errors. The training objective is not a held-out performance result. `score_replay.py` and the HTML report also score the independent quantile profile over the same dates. Both show the zero-buffer baseline. The historical OASIS revision and forecast-vintage limits still apply. These constraints are user-selected scenario inputs. They do not represent CAISO reserve requirements, battery dispatch, grid reliability, or market charges.

On the checked-in code's local 60-day sample, the example settings above scored 360 hours from July 1–15, 2025. At a 9:1 shortage-to-surplus loss ratio, the constrained profile scored 4,841,986.68 weighted MWh, versus 6,293,815.55 for zero buffer and 491,167.78 for the unconstrained quantile. This scenario improved on zero buffer but performed much worse than the quantile because its 12,000 MW-hour daily budget limited the buffer. This is one retrospective sample, not evidence of general performance. The local input data and generated reports are not part of the repository.

Historical OASIS files may be revised, and the downloaded CSVs do not establish when each particular forecast value was first available. The evaluation is a **retrospective replay**, not a certified real-time backtest. Fifteen July days are a reproducibility sample, not evidence of stable savings or model superiority. A broader seasonal holdout and data-vintage validation are required before operational claims.

## Source and license

CAISO query format follows the [OASIS FAQ](https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf#page=2). Data remains in the local cache and is subject to CAISO's terms. Code in this repository is under the MIT License; see `LICENSE`.
