"""Render an offline, inspectable GridReserve replay report."""

import argparse
import csv
from dataclasses import asdict
from datetime import date, datetime
import html
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from decision import BufferPolicy
from constrained_replay import replay_constrained
from lineage import verify_paired_csv
from replay import Hour, replay


PACIFIC = ZoneInfo("America/Los_Angeles")
RATIOS = (1, 4, 9)


def build_payload(
    path: Path,
    history_days: int = 56,
    minimum_samples: int = 7,
    score_from: date | None = None,
    score_through: date | None = None,
    buffer_mode: str = "independent-quantile",
    max_buffer_mw: float | None = None,
    ramp_limit_mw: float | None = None,
    daily_capacity_mwh: float | None = None,
) -> dict:
    if score_from and score_through and score_from > score_through:
        raise ValueError("score_from must be on or before score_through")
    input_sha256, manifest_verified = verify_paired_csv(path)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        hours = [Hour(
            datetime.fromisoformat(row["interval_start_utc"]),
            float(row["forecast_mw"]),
            float(row["actual_mw"]),
        ) for row in reader]
    if any(not math.isfinite(h.forecast_mw) or not math.isfinite(h.actual_mw) for h in hours):
        raise ValueError("paired demand values must be finite")
    if buffer_mode not in {"independent-quantile", "constrained-empirical-lp"}:
        raise ValueError("unknown buffer_mode")
    parameters = (max_buffer_mw, ramp_limit_mw, daily_capacity_mwh)
    if buffer_mode == "constrained-empirical-lp" and any(value is None for value in parameters):
        raise ValueError(
            "constrained-empirical-lp requires max_buffer_mw, ramp_limit_mw, and daily_capacity_mwh"
        )
    if buffer_mode == "independent-quantile" and any(value is not None for value in parameters):
        raise ValueError("buffer constraints require constrained-empirical-lp mode")

    by_ratio = {}
    diagnostics_by_ratio = {}
    for ratio in RATIOS:
        policy = BufferPolicy(ratio, 1)
        if buffer_mode == "constrained-empirical-lp":
            result = replay_constrained(
                hours,
                policy,
                history_days=history_days,
                minimum_samples=minimum_samples,
                max_buffer_mw=max_buffer_mw,
                ramp_limit_mw=ramp_limit_mw,
                daily_capacity_mwh=daily_capacity_mwh,
            )
            by_ratio[ratio] = list(result.scored_hours)
            diagnostics_by_ratio[ratio] = list(result.diagnostics)
        else:
            by_ratio[ratio] = replay(
                hours,
                policy,
                history_days=history_days,
                minimum_samples=minimum_samples,
            )
            diagnostics_by_ratio[ratio] = []
    quantile_by_ratio = (
        by_ratio
        if buffer_mode == "independent-quantile"
        else {
            ratio: replay(
                hours,
                BufferPolicy(ratio, 1),
                history_days=history_days,
                minimum_samples=minimum_samples,
            )
            for ratio in RATIOS
        }
    )
    all_scored = by_ratio[RATIOS[0]]
    included = [index for index, item in enumerate(all_scored)
                if (score_from is None or item.hour.start.astimezone(PACIFIC).date() >= score_from)
                and (score_through is None or item.hour.start.astimezone(PACIFIC).date() <= score_through)]
    scored = [all_scored[index] for index in included]
    if not scored:
        raise ValueError("no scored hours; provide more history or lower minimum samples")
    if any([item.hour.start for item in rows] != [item.hour.start for item in all_scored]
           for rows in by_ratio.values()):
        raise ValueError("replay windows differ across cost ratios")
    if any(
        [item.hour.start for item in rows]
        != [item.hour.start for item in all_scored]
        for rows in quantile_by_ratio.values()
    ):
        raise ValueError("quantile comparison has different scored hours")
    rows = []
    fit_index_by_ratio = {ratio: {} for ratio in RATIOS}
    for ratio in RATIOS:
        by_date: dict[date, list] = {}
        for item in by_ratio[ratio]:
            by_date.setdefault(item.hour.start.astimezone(PACIFIC).date(), []).append(item)
        for target_date, diagnostic in (
            (item.target_date, item) for item in diagnostics_by_ratio[ratio]
        ):
            target_rows = by_date.get(target_date, [])
            if len(target_rows) != len(diagnostic.sample_counts):
                raise ValueError(
                    f"fit diagnostics do not match scored intervals for {target_date}"
                )
            fit_index_by_ratio[ratio].update({
                row.hour.start.isoformat(): {
                    "training_sample_count": diagnostic.sample_counts[index],
                    "pooled_fallback": diagnostic.pooled_fallback[index],
                }
                for index, row in enumerate(target_rows)
            })
    for index in included:
        item = all_scored[index]
        hour = item.hour
        local = hour.start.astimezone(PACIFIC)
        rows.append({
            "day": local.date().isoformat(),
            "hour": local.strftime("%H:%M %Z"),
            "utc": hour.start.isoformat(),
            "forecast": hour.forecast_mw,
            "actual": hour.actual_mw,
            "buffers": {str(r): by_ratio[r][index].buffer_mw for r in RATIOS},
            "quantile_buffers": {
                str(r): quantile_by_ratio[r][index].buffer_mw for r in RATIOS
            },
            "fit": {
                str(r): fit_index_by_ratio[r].get(
                    hour.start.isoformat(),
                    {"training_sample_count": None, "pooled_fallback": None},
                )
                for r in RATIOS
            },
        })
    serialized_diagnostics = {}
    for ratio in RATIOS:
        serialized_diagnostics[str(ratio)] = [
            {
                **asdict(item),
                "target_date": item.target_date.isoformat(),
                "training_cutoff_date": item.training_cutoff_date.isoformat(),
                "training_start_date": item.training_start_date.isoformat(),
                "training_end_date": item.training_end_date.isoformat(),
            }
            for item in diagnostics_by_ratio[ratio]
            if (score_from is None or item.target_date >= score_from)
            and (score_through is None or item.target_date <= score_through)
        ]
    return {
        "source": path.name,
        "input_sha256": input_sha256,
        "input_manifest_verified": manifest_verified,
        "input_hours": len(hours),
        "warmup_hours": len(hours) - len(all_scored),
        "outside_window_hours": len(all_scored) - len(rows),
        "score_from": score_from.isoformat() if score_from else None,
        "score_through": score_through.isoformat() if score_through else None,
        "history_days": history_days,
        "minimum_samples": minimum_samples,
        "buffer_mode": buffer_mode,
        "optimization_parameters": (
            {
                "solver": "OR-Tools GLOP",
                "max_buffer_mw": max_buffer_mw,
                "ramp_limit_mw_per_hour": ramp_limit_mw,
                "daily_capacity_mwh": daily_capacity_mwh,
                "ramp_boundary": "adjacent UTC intervals within each Pacific date; no cross-date ramp constraint",
            }
            if buffer_mode == "constrained-empirical-lp"
            else None
        ),
        "profile_diagnostics_by_cost_ratio": serialized_diagnostics,
        "rows": rows,
    }


def render(payload: dict) -> str:
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    source = html.escape(payload["source"])
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GridReserve replay</title>
<style>
:root {{ color-scheme: light; font-family: system-ui, sans-serif; background: #f5f7fb; color: #142236; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0 auto; max-width: 1100px; padding: 2rem 1rem 4rem; }}
h1 {{ margin-bottom: .3rem; }} p {{ line-height: 1.5; }}
.muted {{ color: #526174; }} .panel {{ background: white; border: 1px solid #ced9e6; border-radius: 12px; padding: 1rem; margin: 1rem 0; }}
.controls {{ display: flex; flex-wrap: wrap; gap: 1rem; align-items: end; }}
label {{ display: grid; gap: .35rem; font-weight: 650; }}
select {{ font: inherit; padding: .55rem; min-width: 11rem; border: 1px solid #8798ad; border-radius: 6px; background: white; color: inherit; }}
.metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .75rem; }}
.metric {{ border-left: 4px solid #2862a5; padding-left: .7rem; min-width: 0; }} .metric strong {{ display: block; font-size: 1.4rem; overflow-wrap: anywhere; }}
svg {{ width: 100%; height: auto; min-height: 230px; background: #fff; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 1rem; }}
.legend span::before {{ content: ''; display: inline-block; width: .9rem; height: .18rem; vertical-align: middle; margin-right: .3rem; background: var(--color); }}
.scroll {{ overflow-x: auto; }} table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: right; padding: .55rem; border-bottom: 1px solid #dce4ed; white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; }} tr.shortfall {{ background: #fff2e9; }}
@media (max-width: 600px) {{
  body {{ padding: 1rem .7rem 3rem; }}
  .panel {{ padding: .75rem; min-width: 0; }}
  .controls {{ display: grid; grid-template-columns: 1fr; }}
  .controls label, .controls select {{ width: 100%; min-width: 0; }}
  .metrics {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<h1>GridReserve replay</h1>
<p class="muted">A historical demand-error buffer simulation for CAISO. Source: {source}. SHA-256: {payload['input_sha256'][:16]}… ({'manifest verified' if payload['input_manifest_verified'] else 'no manifest'}). This is a retrospective comparison; publication times for each historical vintage are unverified. Costs are illustrative weighted MWh, not market dollars or operating reserve requirements.</p>
<div class="panel controls">
  <label for="day">Operating date<select id="day"></select></label>
  <label for="ratio">Shortage : surplus cost<select id="ratio"><option value="1">1 : 1</option><option value="4">4 : 1</option><option value="9" selected>9 : 1</option></select></label>
</div>
<div class="panel"><h2>Evaluation window</h2><div class="metrics" id="overall" aria-live="polite"></div></div>
<div class="panel"><h2>Selected day</h2><div class="metrics" id="metrics" aria-live="polite"></div></div>
<div class="panel"><h2>Profile fit</h2><p id="profile-fit" aria-live="polite"></p></div>
<div class="panel">
  <h2>Hourly demand and buffer</h2>
  <div class="legend"><span style="--color:#2665a8">Day-ahead forecast</span><span style="--color:#d04c2c">Actual</span><span style="--color:#22805a">Selected profile</span><span id="quantile-legend" style="--color:#8957a1">Independent quantile</span></div>
  <svg id="chart" viewBox="0 0 900 330" role="img" aria-label="Hourly demand chart"><title>Hourly forecast, actual and buffered capacity</title></svg>
</div>
<div class="panel scroll"><h2>Hour by hour</h2><table><thead><tr><th scope="col">Pacific hour</th><th scope="col">Forecast MW</th><th scope="col">Actual MW</th><th scope="col">Buffer MW</th><th scope="col">Shortfall MW</th><th scope="col">Cost units</th><th scope="col">Training samples</th><th scope="col">Pooled history</th></tr></thead><tbody id="hours"></tbody></table></div>
<p class="muted" id="method"></p>
<script id="payload" type="application/json">{data}</script>
<script>
const payload = JSON.parse(document.getElementById('payload').textContent);
const daySelect = document.getElementById('day');
const ratioSelect = document.getElementById('ratio');
const allDays = [...new Set(payload.rows.map(r => r.day))];
for (const day of allDays) {{ const option = document.createElement('option'); option.value = day; option.textContent = day; daySelect.append(option); }}
daySelect.value = allDays[allDays.length - 1];
const modeLabel = payload.buffer_mode === 'constrained-empirical-lp' ? 'Constrained empirical-loss LP' : 'Independent empirical quantile';
const constraintText = payload.optimization_parameters ? ` Per-hour cap: ${{number(payload.optimization_parameters.max_buffer_mw)}} MW; daily capacity: ${{number(payload.optimization_parameters.daily_capacity_mwh)}} MW-hours; adjacent-hour ramp cap: ${{number(payload.optimization_parameters.ramp_limit_mw_per_hour)}} MW per hour. No ramp limit applies across Pacific dates.` : '';
const fitNote = payload.buffer_mode === 'constrained-empirical-lp' ? ' Training sample counts and pooled fallback are shown for each interval.' : '';
document.getElementById('method').textContent = `${{modeLabel}}. ${{payload.warmup_hours}} of ${{payload.input_hours}} input hours excluded for warmup; ${{payload.outside_window_hours}} outside the selected evaluation window. History window: ${{payload.history_days}} days, with the prior operating day omitted. Rows with repeated fall clock hours retain distinct time zones.${{constraintText}}${{fitNote}}`;
if (payload.buffer_mode !== 'constrained-empirical-lp') document.getElementById('quantile-legend').hidden = true;
const number = n => Math.round(n).toLocaleString('en-US');
function plot(rows, ratio) {{
  const svg = document.getElementById('chart');
  svg.querySelectorAll('polyline, text').forEach(el => el.remove());
  const lines = [
    ['forecast', '#2665a8', r => r.forecast],
    ['actual', '#d04c2c', r => r.actual],
    ['selected', '#22805a', r => r.forecast + r.buffers[ratio]],
    ...(payload.buffer_mode === 'constrained-empirical-lp' ? [['quantile', '#8957a1', r => r.forecast + r.quantile_buffers[ratio]]] : []),
  ];
  const values = lines.flatMap(([, , read]) => rows.map(read));
  const low = Math.floor(Math.min(...values) / 1000) * 1000;
  const high = Math.ceil(Math.max(...values) / 1000) * 1000 + 1;
  const x = i => 55 + (790 * i / Math.max(1, rows.length - 1));
  const y = v => 285 - 245 * (v - low) / (high - low);
  for (const [, color, read] of lines) {{
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
    line.setAttribute('points', rows.map((r, i) => `${{x(i)}},${{y(read(r))}}`).join(' '));
    line.setAttribute('fill', 'none'); line.setAttribute('stroke', color); line.setAttribute('stroke-width', '3');
    svg.append(line);
  }}
  for (const [value, position] of [[high, 40], [low, 285]]) {{
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', '6'); label.setAttribute('y', String(position)); label.setAttribute('font-size', '14');
    label.textContent = `${{number(value)}} MW`; svg.append(label);
  }}
  for (const i of [...new Set([0, Math.floor(rows.length / 4), Math.floor(rows.length / 2), Math.floor(3 * rows.length / 4), rows.length - 1])]) {{
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    label.setAttribute('x', String(x(i))); label.setAttribute('y', '315');
    label.setAttribute('text-anchor', 'middle'); label.setAttribute('font-size', '14');
    label.textContent = rows[i].hour.split(' ')[0]; svg.append(label);
  }}
}}
const loss = (r, buffer, ratio) => +ratio * Math.max(0, r.actual - r.forecast - buffer) + Math.max(0, buffer - (r.actual - r.forecast));
function metricCards(rows, ratio) {{
  const shortfall = rows.reduce((n, r) => n + Math.max(0, r.actual - r.forecast - r.buffers[ratio]), 0);
  const baselineShortfall = rows.reduce((n, r) => n + Math.max(0, r.actual - r.forecast), 0);
  const cost = rows.reduce((n, r) => n + loss(r, r.buffers[ratio], ratio), 0);
  const quantileCost = rows.reduce((n, r) => n + loss(r, r.quantile_buffers[ratio], ratio), 0);
  const baselineCost = rows.reduce((n, r) => n + loss(r, 0, ratio), 0);
  const cards = [
    ['Hours', String(rows.length)],
    ['Mean actual − forecast', `${{number(rows.reduce((n,r)=>n+r.actual-r.forecast,0)/rows.length)}} MW`],
    ['Mean buffer', `${{number(rows.reduce((n,r)=>n+r.buffers[ratio],0)/rows.length)}} MW`],
    ['Shortfall', `${{number(shortfall)}} MWh vs ${{number(baselineShortfall)}} baseline`],
    ['Weighted cost', `${{number(cost)}} vs ${{number(baselineCost)}} baseline`],
  ];
  if (payload.buffer_mode === 'constrained-empirical-lp') {{
    cards.push(['Independent quantile cost', number(quantileCost)]);
    cards.push(['Selected policy vs quantile', `${{number(cost - quantileCost)}} cost units`]);
  }}
  return cards.map(([title, value]) => {{
    const card = document.createElement('div'); card.className = 'metric';
    const strong = document.createElement('strong'); strong.textContent = value;
    const label = document.createElement('span'); label.textContent = title;
    card.append(strong, label); return card;
  }});
}}
function update() {{
  const rows = payload.rows.filter(r => r.day === daySelect.value);
  const ratio = ratioSelect.value;
  const fit = (payload.profile_diagnostics_by_cost_ratio[ratio] || []).find(item => item.target_date === daySelect.value);
  document.getElementById('profile-fit').textContent = fit ? `${{fit.solver_name}} (${{fit.solver_version}}), ${{fit.solver_status}}. Training samples: ${{fit.training_start_date}} through ${{fit.training_end_date}}; cutoff ${{fit.training_cutoff_date}}. Pooled fallback: ${{fit.pooled_fallback.filter(Boolean).length}} of ${{fit.pooled_fallback.length}} intervals. Capacity used: ${{number(fit.capacity_used_mwh)}} of ${{number(fit.daily_capacity_mwh)}} MW-hours. Per-hour cap reached in ${{fit.cap_binding_slots}} intervals. Maximum adjacent ramp rate: ${{fit.maximum_ramp_rate_mw_per_hour}} MW/hour.` : 'No constrained profile fit is active. The selected buffer is the independent empirical quantile.';
  document.getElementById('overall').replaceChildren(...metricCards(payload.rows, ratio));
  document.getElementById('metrics').replaceChildren(...metricCards(rows, ratio));
  document.getElementById('hours').replaceChildren(...rows.map(r => {{
    const tr = document.createElement('tr');
    const miss = Math.max(0, r.actual - r.forecast - r.buffers[ratio]);
    if (miss > 0) tr.className = 'shortfall';
    const fit = r.fit[ratio];
    for (const value of [r.hour, number(r.forecast), number(r.actual), number(r.buffers[ratio]), number(miss), number(loss(r, r.buffers[ratio], ratio)), fit.training_sample_count === null ? '—' : String(fit.training_sample_count), fit.pooled_fallback === null ? '—' : (fit.pooled_fallback ? 'Yes' : 'No')]) {{
      const td = document.createElement('td'); td.textContent = value; tr.append(td);
    }}
    return tr;
  }}));
  plot(rows, ratio);
}}
daySelect.addEventListener('change', update); ratioSelect.addEventListener('change', update); update();
</script>
</body>
</html>'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_csv", type=Path)
    parser.add_argument("output_html", type=Path)
    parser.add_argument("--history-days", type=int, default=56)
    parser.add_argument("--minimum-samples", type=int, default=7)
    parser.add_argument("--score-from", type=date.fromisoformat)
    parser.add_argument("--score-through", type=date.fromisoformat)
    parser.add_argument(
        "--buffer-mode",
        choices=("independent-quantile", "constrained-empirical-lp"),
        default="independent-quantile",
    )
    parser.add_argument("--max-buffer-mw", type=float)
    parser.add_argument("--ramp-limit-mw", type=float)
    parser.add_argument("--daily-capacity-mwh", type=float)
    args = parser.parse_args()
    try:
        if args.paired_csv.resolve() == args.output_html.resolve():
            raise ValueError("output HTML must differ from paired input")
        payload = build_payload(args.paired_csv, args.history_days, args.minimum_samples,
                                args.score_from, args.score_through, args.buffer_mode,
                                args.max_buffer_mw, args.ramp_limit_mw,
                                args.daily_capacity_mwh)
        with args.output_html.open("x", encoding="utf-8") as stream:
            stream.write(render(payload))
    except (OSError, ImportError, RuntimeError, ValueError, KeyError, csv.Error) as error:
        print(f"Cannot render report: {error}", file=sys.stderr)
        return 1
    print(args.output_html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
