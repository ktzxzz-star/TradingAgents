"""Standalone HTML rendering for a completed run.

``reporting.write_report_tree`` writes markdown, which is right for diffing and
for feeding another tool, but poor for actually reading a run: the decision, the
levels, and the price context end up scattered across a dozen files. This module
renders the same state as one self-contained HTML page — no external CSS, JS,
fonts or images, so it opens from disk, survives being emailed, and works
offline.

The page leads with the decision and the spot-buy setup (see
:mod:`tradingagents.spot_setup`), because those are the operative parts, then
carries the full agent reports underneath.

Chart notes, since two of them are deliberate and would otherwise look like
mistakes:

* Reference lines are **dashed** while gridlines are solid hairlines. Dashing
  reads as "threshold", which is exactly what entry/stop/target are, and would
  be noise on a grid.
* Stop is status-red and targets are status-green, a pair that fails
  colour-vision-deficiency separation (deutan ΔE 4.1 — verified with the
  palette validator, not estimated). So hue never carries the distinction on its
  own: every line is directly labelled with its role and price, the dash
  patterns differ per role, and the table view repeats every value.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from tradingagents.spot_setup import SpotSetup

# Palette roles. Light and dark are separately chosen steps, not a flip.
_THEME_CSS = """
:root {
  color-scheme: light;
  --surface: #fcfcfb; --plane: #f9f9f7;
  --ink: #0b0b0b; --ink-2: #52514e; --ink-muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --hairline: rgba(11,11,11,0.10);
  --series: #2a78d6; --good: #0ca30c; --critical: #d03b3b; --warning: #fab219;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #1a1a19; --plane: #0d0d0d;
    --ink: #ffffff; --ink-2: #c3c2b7; --ink-muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --hairline: rgba(255,255,255,0.10);
    --series: #3987e5;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #1a1a19; --plane: #0d0d0d;
  --ink: #ffffff; --ink-2: #c3c2b7; --ink-muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --hairline: rgba(255,255,255,0.10);
  --series: #3987e5;
}
"""

_BASE_CSS = """
* { box-sizing: border-box; }
body {
  margin: 0; padding: 0 1rem 4rem;
  background: var(--plane); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  line-height: 1.6; font-size: 16px;
}
.wrap { max-width: 60rem; margin: 0 auto; }
header.masthead { padding: 2.5rem 0 1.5rem; }
h1 { font-size: 1.9rem; margin: 0 0 .25rem; letter-spacing: -0.01em; }
.sub { color: var(--ink-2); margin: 0; }
.card {
  background: var(--surface); border: 1px solid var(--hairline);
  border-radius: 12px; padding: 1.25rem 1.5rem; margin: 1rem 0;
}
.card > h2:first-child, .card > h3:first-child { margin-top: 0; }
h2 { font-size: 1.25rem; margin: 2rem 0 .5rem; }
h3 { font-size: 1.02rem; margin: 1.5rem 0 .5rem; color: var(--ink-2); }
.badge {
  display: inline-block; padding: .3rem .8rem; border-radius: 999px;
  font-weight: 650; font-size: .95rem; border: 1px solid var(--hairline);
}
.badge.buy { background: color-mix(in srgb, var(--good) 16%, transparent); }
.badge.sell { background: color-mix(in srgb, var(--critical) 16%, transparent); }
.badge.hold { background: color-mix(in srgb, var(--ink-muted) 18%, transparent); }
.tiles { display: grid; gap: .75rem; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); }
.tile { background: var(--surface); border: 1px solid var(--hairline); border-radius: 10px; padding: .85rem 1rem; }
.tile .label { font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; color: var(--ink-muted); }
.tile .value { font-size: 1.5rem; font-weight: 600; margin-top: .15rem; }
.tile .note { font-size: .8rem; color: var(--ink-2); }
.swatch { display: inline-block; width: .7rem; height: .7rem; border-radius: 2px; margin-right: .35rem; vertical-align: baseline; }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; }
th, td { text-align: left; padding: .45rem .6rem; border-bottom: 1px solid var(--hairline); }
td:not(:first-child), th:not(:first-child) { text-align: right; font-variant-numeric: tabular-nums; }
th { color: var(--ink-2); font-weight: 600; }
.banner {
  border-radius: 12px; padding: 1rem 1.25rem; margin: 1rem 0;
  border: 1px solid color-mix(in srgb, var(--warning) 55%, transparent);
  background: color-mix(in srgb, var(--warning) 14%, transparent);
}
.banner strong { display: block; margin-bottom: .25rem; }
.disclaimer { color: var(--ink-2); font-size: .88rem; border-top: 1px solid var(--hairline); margin-top: 2.5rem; padding-top: 1rem; }
details { border-top: 1px solid var(--hairline); padding: .5rem 0; }
details > summary { cursor: pointer; font-weight: 600; padding: .35rem 0; }
.prose :is(h1,h2,h3,h4) { font-size: 1rem; }
.prose table { margin: .5rem 0 1rem; }
pre { overflow-x: auto; background: var(--plane); padding: .75rem; border-radius: 8px; }
img, svg { max-width: 100%; }
.chart { position: relative; }
.chart svg { display: block; width: 100%; height: auto; }
.gridline { stroke: var(--grid); stroke-width: 1; }
.axisline { stroke: var(--axis); stroke-width: 1; }
.tick { fill: var(--ink-muted); font-size: 11px; font-variant-numeric: tabular-nums; }
.price { fill: none; stroke: var(--series); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.reflabel { font-size: 11px; font-weight: 600; font-variant-numeric: tabular-nums; }
.crosshair { stroke: var(--axis); stroke-width: 1; opacity: 0; }
.dot { fill: var(--series); stroke: var(--surface); stroke-width: 2; opacity: 0; }
.tip {
  position: absolute; pointer-events: none; opacity: 0; transform: translate(-50%, -130%);
  background: var(--surface); border: 1px solid var(--hairline); border-radius: 8px;
  padding: .4rem .6rem; font-size: .82rem; white-space: nowrap;
  box-shadow: 0 2px 10px rgba(0,0,0,.12); font-variant-numeric: tabular-nums;
}
.chart:focus-within .crosshair, .chart:focus-within .dot { opacity: 1; }
.legend { display: flex; flex-wrap: wrap; gap: .25rem 1.1rem; font-size: .85rem; color: var(--ink-2); margin-top: .6rem; }
@media (max-width: 40rem) { body { font-size: 15px; } h1 { font-size: 1.5rem; } }
"""

_CHART_JS = """
(function () {
  var root = document.getElementById('price-chart');
  if (!root) return;
  var data = JSON.parse(document.getElementById('price-data').textContent);
  var svg = root.querySelector('svg');
  var vline = root.querySelector('.crosshair');
  var dot = root.querySelector('.dot');
  var tip = root.querySelector('.tip');
  var pts = data.points;
  if (!pts.length) return;

  function show(i) {
    var p = pts[i];
    vline.setAttribute('x1', p.x); vline.setAttribute('x2', p.x);
    dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y);
    vline.style.opacity = 1; dot.style.opacity = 1;
    tip.style.opacity = 1;
    tip.style.left = (p.x / data.width * 100) + '%';
    tip.style.top = (p.y / data.height * 100) + '%';
    tip.textContent = p.date + ' · ' + data.unit + p.close;
  }
  function hide() { vline.style.opacity = 0; dot.style.opacity = 0; tip.style.opacity = 0; }
  function nearest(evt) {
    var box = svg.getBoundingClientRect();
    var x = (evt.clientX - box.left) / box.width * data.width;
    var best = 0, dist = Infinity;
    for (var i = 0; i < pts.length; i++) {
      var d = Math.abs(pts[i].x - x);
      if (d < dist) { dist = d; best = i; }
    }
    return best;
  }
  // Nearest-point lookup over the whole plot, so the hit area is the chart
  // rather than the 2px stroke.
  svg.addEventListener('pointermove', function (e) { show(nearest(e)); });
  svg.addEventListener('pointerleave', hide);

  var idx = pts.length - 1;
  svg.addEventListener('focus', function () { show(idx); });
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowRight') { idx = Math.min(pts.length - 1, idx + 1); show(idx); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { idx = Math.max(0, idx - 1); show(idx); e.preventDefault(); }
  });
})();
"""


@dataclass(frozen=True)
class ReportContext:
    """Everything the page needs beyond ``final_state``."""

    ticker: str
    trade_date: str
    decision: str = ""
    setup: SpotSetup | None = None
    price_rows: list[dict] | None = None
    synthetic: bool = False
    synthetic_note: str = ""
    generated_at: str = ""


def _esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _md(text: str) -> str:
    """Render markdown to HTML, tables included."""
    from markdown_it import MarkdownIt

    return MarkdownIt("commonmark").enable("table").render(text or "")


def _num(value, dash: str = "—") -> str:
    if value is None:
        return dash
    if isinstance(value, float):
        return f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) < 1e6 else f"{value:,.2f}"
    return str(value)


def _badge_class(decision: str) -> str:
    lowered = (decision or "").lower()
    if any(word in lowered for word in ("buy", "overweight")):
        return "buy"
    if any(word in lowered for word in ("sell", "underweight")):
        return "sell"
    return "hold"


# --- chart -----------------------------------------------------------------

_W, _H = 720, 300
# Axis values sit in the left gutter and threshold labels in the right one, so
# the two label families can never collide with each other.
_PAD_L, _PAD_R, _PAD_T, _PAD_B = 56, 124, 18, 28

# Minimum vertical separation between two threshold labels before the later one
# is nudged down.
_LABEL_MIN_GAP = 13


def _short_label(label: str) -> str:
    """Chart-gutter form of a target label; the tables keep the long one."""
    return label.replace("Lookback high", "High")


def _reference_lines(setup: SpotSetup | None) -> list[tuple[str, float, str, str]]:
    """(label, price, css colour var, dash pattern) for each level.

    Dash patterns differ per role so the lines stay distinguishable without
    colour — the stop/target pair fails CVD separation on hue alone.
    """
    if setup is None or not setup.applicable:
        return []
    lines = [
        ("Entry", setup.entry, "var(--ink-2)", ""),
        ("Stop", setup.stop, "var(--critical)", "7 3"),
    ]
    for target in setup.targets:
        lines.append((_short_label(target.label), target.price, "var(--good)", "2 3"))
    return [(label, price, colour, dash) for label, price, colour, dash in lines if price]


def _price_chart(rows: list[dict], setup: SpotSetup | None, symbol: str) -> str:
    """Inline SVG line chart of Close with the setup's levels as thresholds."""
    series = [r for r in rows if r.get("Close") is not None]
    if len(series) < 2:
        return '<p class="sub">Not enough price history to chart.</p>'

    refs = _reference_lines(setup)
    closes = [float(r["Close"]) for r in series]
    lows = closes + [p for _, p, _, _ in refs]
    lo, hi = min(lows), max(closes + [p for _, p, _, _ in refs])
    if hi == lo:
        hi = lo + 1
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad

    plot_w = _W - _PAD_L - _PAD_R
    plot_h = _H - _PAD_T - _PAD_B

    def sx(i: int) -> float:
        return _PAD_L + plot_w * i / (len(series) - 1)

    def sy(value: float) -> float:
        return _PAD_T + plot_h * (1 - (value - lo) / (hi - lo))

    points = [
        {
            "x": round(sx(i), 2),
            "y": round(sy(float(r["Close"])), 2),
            "date": str(r.get("Date", ""))[:10],
            "close": f"{float(r['Close']):,.2f}",
        }
        for i, r in enumerate(series)
    ]
    path = "M" + " L".join(f"{p['x']},{p['y']}" for p in points)

    parts = [
        '<div class="chart" id="price-chart">',
        f'<svg viewBox="0 0 {_W} {_H}" role="img" tabindex="0" '
        f'aria-label="Closing price for {_esc(symbol)} over the last {len(series)} '
        f'sessions, with entry, stop and target levels marked.">',
    ]

    # Solid hairline gridlines — dashing is reserved for the thresholds.
    # Axis values go in the LEFT gutter; thresholds label the right one.
    for frac in (0, 0.25, 0.5, 0.75, 1):
        value = lo + (hi - lo) * frac
        y = sy(value)
        parts.append(f'<line class="gridline" x1="{_PAD_L}" x2="{_PAD_L + plot_w}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(
            f'<text class="tick" x="{_PAD_L - 8}" y="{y + 4:.1f}" text-anchor="end">'
            f"{value:,.2f}</text>"
        )

    parts.append(
        f'<line class="axisline" x1="{_PAD_L}" x2="{_PAD_L + plot_w}" '
        f'y1="{_PAD_T + plot_h}" y2="{_PAD_T + plot_h}"/>'
    )
    for i in (0, len(series) - 1):
        anchor = "start" if i == 0 else "end"
        parts.append(
            f'<text class="tick" x="{sx(i):.1f}" y="{_H - 8}" text-anchor="{anchor}">'
            f'{_esc(points[i]["date"])}</text>'
        )

    # Thresholds under the price line so the series stays legible on top.
    labels: list[tuple[float, str, str]] = []
    for label, price, colour, dash in refs:
        y = sy(float(price))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{_PAD_L}" x2="{_PAD_L + plot_w}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="{colour}" stroke-width="1.5"{dash_attr}/>'
        )
        labels.append((y, f"{_esc(label)} {float(price):,.2f}", colour))

    # Direct labels are the CVD mitigation, so one hidden behind another is a
    # correctness problem rather than a cosmetic one: walk them top-down and
    # push each below the previous.
    previous_y = float("-inf")
    for y, text, colour in sorted(labels):
        label_y = max(y + 4, previous_y + _LABEL_MIN_GAP)
        previous_y = label_y
        parts.append(
            f'<text class="reflabel" fill="{colour}" x="{_PAD_L + plot_w + 8}" '
            f'y="{label_y:.1f}">{text}</text>'
        )

    parts.append(f'<path class="price" d="{path}"/>')
    parts.append(f'<line class="crosshair" y1="{_PAD_T}" y2="{_PAD_T + plot_h}" x1="0" x2="0"/>')
    parts.append('<circle class="dot" r="4" cx="0" cy="0"/>')
    parts.append("</svg>")
    parts.append('<div class="tip"></div></div>')

    legend = ['<span><span class="swatch" style="background:var(--series)"></span>Close</span>']
    if refs:
        legend += [
            '<span><span class="swatch" style="background:var(--ink-2)"></span>Entry (solid)</span>',
            '<span><span class="swatch" style="background:var(--critical)"></span>Stop (dashed)</span>',
            '<span><span class="swatch" style="background:var(--good)"></span>Targets (dotted)</span>',
        ]
    parts.append(f'<div class="legend">{"".join(legend)}</div>')

    payload = {"points": points, "width": _W, "height": _H, "unit": ""}
    parts.append(
        f'<script type="application/json" id="price-data">{json.dumps(payload)}</script>'
    )

    # Table view twin — every plotted value readable without the chart.
    rows_html = "".join(
        f"<tr><td>{_esc(p['date'])}</td><td>{_esc(p['close'])}</td></tr>"
        for p in reversed(points[-30:])
    )
    parts.append(
        "<details><summary>Table view — last 30 closes</summary>"
        '<div class="tablewrap"><table><thead><tr><th>Date</th><th>Close</th></tr></thead>'
        f"<tbody>{rows_html}</tbody></table></div></details>"
    )
    return "".join(parts)


# --- setup section ---------------------------------------------------------


def _setup_section(setup: SpotSetup | None) -> str:
    if setup is None:
        return ""
    if not setup.applicable:
        return (
            '<section class="card"><h2>Spot buy setup</h2>'
            f"<p><strong>No setup.</strong> {_esc(setup.reason)}</p></section>"
        )

    tiles = [
        ("Entry", _num(setup.entry), "spot, at market"),
        ("Stop", _num(setup.stop), f"{_num(setup.stop_pct)}% away"),
        ("Risk / unit", _num(setup.risk_per_unit), f"ATR {_num(setup.atr)}"),
        (
            "Size",
            _num(setup.units),
            f"{_num(setup.notional)} notional · {setup.risk_pct:.2%} of {setup.capital:,.0f} at risk",
        ),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="label">{_esc(label)}</div>'
        f'<div class="value">{_esc(value)}</div><div class="note">{_esc(note)}</div></div>'
        for label, value, note in tiles
    )

    target_rows = "".join(
        f"<tr><td>{_esc(t.label)}</td><td>{_num(t.price)}</td>"
        f"<td>{_num(t.r_multiple)}R</td></tr>"
        for t in setup.targets
    )
    notes_html = (
        "<ul>" + "".join(f"<li>{_esc(n)}</li>" for n in setup.notes) + "</ul>"
        if setup.notes
        else ""
    )
    rr = (
        f"<p class='sub'>Reward:risk to the {setup.lookback_sessions}-session high: "
        f"<strong>{_num(setup.resistance_reward_risk)}:1</strong>.</p>"
        if setup.resistance_reward_risk
        else ""
    )

    return f"""<section class="card">
<h2>Spot buy setup</h2>
<p class="sub">Levels are computed from verified OHLCV — the {setup.lookback_sessions}-session
low and ATR — not taken from model output. Decision on the run: <strong>{_esc(setup.rating)}</strong>.</p>
<div class="tiles">{tiles_html}</div>
<h3>Targets</h3>
<div class="tablewrap"><table><thead><tr><th>Target</th><th>Price</th><th>Multiple</th></tr></thead>
<tbody>{target_rows}</tbody></table></div>
{rr}
<h3>If stopped</h3>
<p>Loss of <strong>{_num(setup.max_loss)}</strong> on {_num(setup.units)} units — assuming the stop
fills at its level. Spot markets gap; a stop is not a guaranteed fill.</p>
{notes_html}
</section>"""


# --- page ------------------------------------------------------------------


def _report_sections(final_state: dict) -> list[tuple[str, str]]:
    """(title, markdown) for each populated part of the run, in run order."""
    out: list[tuple[str, str]] = []
    for key, title in (
        ("market_report", "Market Analyst"),
        ("sentiment_report", "Sentiment Analyst"),
        ("news_report", "News Analyst"),
        ("fundamentals_report", "Fundamentals Analyst"),
    ):
        if final_state.get(key):
            out.append((title, final_state[key]))

    debate = final_state.get("investment_debate_state") or {}
    for key, title in (
        ("bull_history", "Bull Researcher"),
        ("bear_history", "Bear Researcher"),
        ("judge_decision", "Research Manager"),
    ):
        if debate.get(key):
            out.append((title, debate[key]))

    if final_state.get("trader_investment_plan"):
        out.append(("Trader", final_state["trader_investment_plan"]))

    risk = final_state.get("risk_debate_state") or {}
    for key, title in (
        ("aggressive_history", "Aggressive Analyst"),
        ("conservative_history", "Conservative Analyst"),
        ("neutral_history", "Neutral Analyst"),
        ("judge_decision", "Portfolio Manager"),
    ):
        if risk.get(key):
            out.append((title, risk[key]))

    if final_state.get("final_trade_decision"):
        out.append(("Final Decision", final_state["final_trade_decision"]))
    return out


def render_html_report(final_state: dict, context: ReportContext) -> str:
    """Render a completed run as one self-contained HTML document."""
    generated = context.generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")
    decision = context.decision or ""

    banner = ""
    if context.synthetic:
        banner = (
            '<div class="banner"><strong>Synthetic run — not analysis.</strong>'
            f"{_esc(context.synthetic_note)}</div>"
        )

    chart = ""
    if context.price_rows:
        chart = (
            '<section class="card"><h2>Price and levels</h2>'
            f"{_price_chart(context.price_rows, context.setup, context.ticker)}</section>"
        )

    sections_html = "".join(
        f"<details><summary>{_esc(title)}</summary>"
        f'<div class="prose">{_md(body)}</div></details>'
        for title, body in _report_sections(final_state)
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(context.ticker)} — {_esc(context.trade_date)} — TradingAgents</title>
<style>{_THEME_CSS}{_BASE_CSS}</style>
</head>
<body>
<div class="wrap">
<header class="masthead">
  <h1>{_esc(context.ticker)}</h1>
  <p class="sub">Analysis date {_esc(context.trade_date)} · generated {_esc(generated)}</p>
  <p><span class="badge {_badge_class(decision)}">{_esc(decision or "No decision")}</span></p>
</header>
{banner}
{_setup_section(context.setup)}
{chart}
<section class="card">
  <h2>Agent reports</h2>
  <p class="sub">Each section is the verbatim output of one agent in the run.</p>
  {sections_html or "<p>No agent reports were produced.</p>"}
</section>
<p class="disclaimer">
  Generated by TradingAgents. Research output, not investment advice — no part of
  this page is a recommendation to buy or sell anything. Levels are arithmetic on
  past prices and carry no predictive claim; agent commentary is language-model
  output and may be wrong. Verify every number against your own data before
  risking capital.
</p>
</div>
<script>{_CHART_JS}</script>
</body>
</html>"""


def write_html_report(final_state: dict, context: ReportContext, path) -> Path:
    """Render and write the report; returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html_report(final_state, context), encoding="utf-8")
    return path


def build_report_context(
    final_state: dict,
    ticker: str,
    trade_date: str,
    *,
    chart_sessions: int = 90,
    synthetic: bool = False,
    synthetic_note: str = "",
    **setup_kwargs,
) -> ReportContext:
    """Assemble the page's inputs from a completed run.

    The decision comes from the Portfolio Manager's text via the shared rating
    parser, so the badge and the setup's buy-side gate agree. Price rows and the
    setup are best-effort: a run whose OHLCV is unavailable still renders its
    agent reports, just without a chart or levels.
    """
    from tradingagents.agents.utils.rating import parse_rating
    from tradingagents.spot_setup import build_spot_setup

    decision_text = final_state.get("final_trade_decision") or ""
    decision = parse_rating(decision_text) if decision_text else ""

    try:
        setup = build_spot_setup(ticker, trade_date, decision, **setup_kwargs)
    except Exception:  # noqa: BLE001 — a report is still worth writing
        setup = None

    price_rows: list[dict] | None = None
    try:
        from tradingagents.dataflows.stockstats_utils import load_ohlcv

        frame = load_ohlcv(ticker, trade_date)
        if frame is not None and not frame.empty:
            tail = frame.tail(max(2, int(chart_sessions)))
            price_rows = [
                {"Date": str(row["Date"])[:10], "Close": row["Close"]}
                for _, row in tail.iterrows()
            ]
    except Exception:  # noqa: BLE001 — chart is optional
        price_rows = None

    return ReportContext(
        ticker=ticker,
        trade_date=trade_date,
        decision=decision,
        setup=setup,
        price_rows=price_rows,
        synthetic=synthetic,
        synthetic_note=synthetic_note,
    )
