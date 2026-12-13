# GridReserve

GridReserve replays a planning choice against [California ISO OASIS demand forecasts](https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf#page=2): how much *demand-error buffer* would have covered misses in the published day-ahead forecast under different shortage and surplus penalties? It gives an inspectable daily report, UTC-aligned decisions and source hashes. It does **not** estimate actual operating reserve requirements or market charges.

The current executable comparison is the published forecast with zero extra buffer versus a rolling quantile buffer. [Chronos-3 Tiny](https://huggingface.co/amazon/chronos-3-tiny) is an optional benchmark under development. The project does not need an API key or a hosted service.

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

## Data contract

- Source: CAISO OASIS `SLD_FCST`, `market_run_id=DAM` and `ACTUAL`, `TAC_AREA_NAME=CA ISO-TAC`.
- Series: `SYS_FCST_DA_MW` and `SYS_FCST_ACT_MW`, paired on `INTERVALSTARTTIME_GMT`. The [CAISO interface specification](https://www.caiso.com/documents/oasis-interfacespecification_v5_1_1clean_fall2017release.pdf#page=28) defines the first as a day-ahead hourly demand forecast and the second as hourly actual demand.
- Every paired interval is exactly one UTC hour. The importer rejects missing, duplicated, nonfinite or misaligned records, and retains both hours when the Pacific clock repeats in autumn.
- Each paired CSV has a sidecar manifest with ZIP, CSV-member and output SHA-256 hashes. The combiner checks output hashes and uninterrupted hourly continuity.
- Raw archives, manifests, generated reports, and model weights live under ignored `data/` or `.venv/`; they are not committed.

## Replay method and limits

For each hour, let `e = actual MW − day-ahead forecast MW` and `b ≥ 0` be the extra demand buffer in MW. The illustrative hourly loss is `shortage_cost × max(e − b, 0) + surplus_cost × max(b − e, 0)`. The trailing empirical quantile at `shortage_cost / (shortage_cost + surplus_cost)` minimizes this loss on the training errors. The report lets you switch between 1:1, 4:1 and 9:1 ratios. Aggregated loss is in illustrative weighted MWh, **not dollars**.

Training uses up to 56 prior Pacific operating days and omits the immediately preceding day. It prefers errors from the same local clock hour; a pooled fallback is used until seven same-hour observations are available. July scores are computed only after the July day being scored is reached. Warmup and hours outside the selected evaluation window are reported separately. The report shows individual shortfalls and costs, so one date can be checked by hand.

Historical OASIS files may be revised, and the downloaded CSVs do not establish when each particular forecast value was first available. The evaluation is a **retrospective replay**, not a certified real-time backtest. Fifteen July days are a reproducibility sample, not evidence of stable savings or model superiority. A broader seasonal holdout and data-vintage validation are required before operational claims.

## Source and license

CAISO query format follows the [OASIS FAQ](https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf#page=2). Data remains in the local cache and is subject to CAISO's terms. Code in this repository is under the MIT License; see `LICENSE`.
