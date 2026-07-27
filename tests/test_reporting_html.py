"""Tests for the standalone HTML report.

Two properties matter beyond "it renders": the page must be self-contained (it
is opened from disk and emailed around, so a remote asset would simply be
missing), and a synthetic run must be unmistakable.
"""

import re
import tempfile
import unittest
from pathlib import Path

from tradingagents.reporting_html import (
    ReportContext,
    build_report_context,
    render_html_report,
    write_html_report,
)
from tradingagents.spot_setup import SpotSetup, SpotTarget

_STATE = {
    "market_report": "## Market\n\n| Field | Value |\n|---|---:|\n| Close | 101.00 |",
    "sentiment_report": "Sentiment prose.",
    "news_report": "News prose.",
    "investment_debate_state": {
        "bull_history": "Bull says up.",
        "bear_history": "Bear says down.",
        "judge_decision": "**Recommendation**: Buy",
    },
    "trader_investment_plan": "**Action**: Buy",
    "risk_debate_state": {
        "aggressive_history": "Aggressive.",
        "conservative_history": "Conservative.",
        "neutral_history": "Neutral.",
        "judge_decision": "**Rating**: Buy",
    },
    "final_trade_decision": "**Rating**: Buy\n\n**Executive Summary**: ok",
    "trade_date": "2026-07-26",
}

_SETUP = SpotSetup(
    symbol="BTC-USD",
    as_of_date="2026-07-26",
    applicable=True,
    rating="Buy",
    close=100.0, atr=3.0, swing_low=95.0, swing_high=110.0,
    entry=100.0, stop=93.5, risk_per_unit=6.5, stop_pct=6.5,
    targets=(
        SpotTarget("1R", 106.5, 1.0),
        SpotTarget("Lookback high (20d)", 110.0, 1.54),
    ),
    units=15.38, notional=1538.0, max_loss=100.0, resistance_reward_risk=1.54,
)

_ROWS = [{"Date": f"2026-07-{d:02d}", "Close": 95.0 + d} for d in range(1, 27)]


def _ctx(**kwargs) -> ReportContext:
    base = {
        "ticker": "BTC-USD",
        "trade_date": "2026-07-26",
        "decision": "Buy",
        "setup": _SETUP,
        "price_rows": _ROWS,
    }
    base.update(kwargs)
    return ReportContext(**base)


class TestSelfContained(unittest.TestCase):
    def test_no_external_resources(self):
        # A CDN link or remote font would silently break offline / in email.
        html = render_html_report(_STATE, _ctx())
        refs = re.findall(r'(?:src|href)\s*=\s*"([^"]+)"', html)
        self.assertEqual([r for r in refs if not r.startswith("#")], [])

    def test_has_a_doctype_title_and_viewport(self):
        html = render_html_report(_STATE, _ctx())
        self.assertTrue(html.lstrip().lower().startswith("<!doctype html>"))
        self.assertIn("<title>BTC-USD", html)
        self.assertIn("width=device-width", html)

    def test_dark_mode_is_declared_for_both_signals(self):
        html = render_html_report(_STATE, _ctx())
        self.assertIn("prefers-color-scheme: dark", html)
        self.assertIn('[data-theme="dark"]', html)


class TestSyntheticLabelling(unittest.TestCase):
    def test_banner_appears_only_when_flagged(self):
        self.assertNotIn("Synthetic run", render_html_report(_STATE, _ctx()))
        flagged = render_html_report(
            _STATE, _ctx(synthetic=True, synthetic_note="Stub output.")
        )
        self.assertIn("Synthetic run", flagged)
        self.assertIn("Stub output.", flagged)

    def test_disclaimer_is_always_present(self):
        self.assertIn("not investment advice", render_html_report(_STATE, _ctx()))


class TestSetupSection(unittest.TestCase):
    def test_levels_are_rendered(self):
        html = render_html_report(_STATE, _ctx())
        self.assertIn("Spot buy setup", html)
        for value in ("100", "93.5", "106.5"):
            self.assertIn(value, html)

    def test_non_applicable_setup_states_the_reason(self):
        setup = SpotSetup(
            symbol="BTC-USD", as_of_date="2026-07-26", applicable=False,
            rating="Hold", reason="Decision is Hold.",
        )
        html = render_html_report(_STATE, _ctx(setup=setup, decision="Hold"))
        self.assertIn("No setup", html)
        self.assertIn("Decision is Hold.", html)
        self.assertNotIn("Targets", html)

    def test_missing_setup_omits_the_section(self):
        html = render_html_report(_STATE, _ctx(setup=None))
        self.assertNotIn("Spot buy setup", html)


class TestChart(unittest.TestCase):
    def test_every_level_is_directly_labelled(self):
        # Stop-red and target-green fail CVD separation, so the text labels are
        # the mitigation, not decoration. Losing one is an accessibility bug.
        html = render_html_report(_STATE, _ctx())
        for label in ("Entry", "Stop", "1R", "High (20d)"):
            self.assertIn(label, html)

    def test_reference_lines_use_distinct_dash_patterns(self):
        html = render_html_report(_STATE, _ctx())
        self.assertIn('stroke-dasharray="7 3"', html)  # stop
        self.assertIn('stroke-dasharray="2 3"', html)  # targets

    def test_table_view_twin_exists(self):
        html = render_html_report(_STATE, _ctx())
        self.assertIn("Table view", html)
        self.assertIn("2026-07-26", html)

    def test_chart_is_omitted_without_price_rows(self):
        html = render_html_report(_STATE, _ctx(price_rows=None))
        self.assertNotIn("<svg", html)

    def test_too_few_rows_degrades_to_a_message(self):
        html = render_html_report(_STATE, _ctx(price_rows=[{"Date": "2026-07-01", "Close": 1.0}]))
        self.assertIn("Not enough price history", html)


class TestContentEscaping(unittest.TestCase):
    def test_ticker_is_escaped(self):
        html = render_html_report(_STATE, _ctx(ticker="<script>x</script>"))
        self.assertNotIn("<script>x</script>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_markdown_tables_become_html_tables(self):
        html = render_html_report(_STATE, _ctx())
        self.assertIn("<table>", html)


class TestWriteAndBuild(unittest.TestCase):
    def test_write_creates_the_file_and_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "report.html"
            written = write_html_report(_STATE, _ctx(), path)
            self.assertTrue(written.exists())
            self.assertIn("BTC-USD", written.read_text(encoding="utf-8"))

    def test_build_context_reads_the_decision_from_the_final_state(self):
        # Price data is absent here, so this also pins the degrade path.
        context = build_report_context(_STATE, "BTC-USD", "2026-07-26")
        self.assertEqual(context.decision, "Buy")
        self.assertEqual(context.ticker, "BTC-USD")


if __name__ == "__main__":
    unittest.main()
