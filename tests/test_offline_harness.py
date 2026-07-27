"""Tests for the keyless offline harness in ``scripts/``.

The harness exists so the pipeline can be run end to end with no API keys and no
network. It leans on two things that live outside it — the ``VENDOR_METHODS``
registry and the shipped Pydantic output schemas — so these tests pin the
contract in both directions: the stub must satisfy the real schemas, and the
method names the harness overrides must still exist.
"""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.offline_demo import (
    OFFLINE_IMPLS,
    OFFLINE_VENDORS,
    assert_no_network,
    build_fixture_ohlcv,
    register_offline_vendor,
    seed_ohlcv_cache,
)
from scripts.offline_llm_stub import ARG_HINTS, build_reply, configure as configure_stub, synth
from tradingagents.agents.schemas import (
    PortfolioDecision,
    ResearchPlan,
    SentimentReport,
    TraderProposal,
)
from tradingagents.agents.utils.macro_data_tools import get_macro_indicators
from tradingagents.agents.utils.technical_indicators_tools import get_indicators


class TestSchemaSynthesis(unittest.TestCase):
    """``synth`` must produce values the shipped schemas actually accept."""

    def test_every_structured_schema_validates(self):
        # A stub that emits values the real schemas reject would send every
        # structured agent down the free-text fallback, and the harness would
        # "pass" while testing nothing.
        for model in (ResearchPlan, TraderProposal, PortfolioDecision, SentimentReport):
            with self.subTest(schema=model.__name__):
                model.model_validate(synth(model.model_json_schema()))

    def test_bounded_number_respects_range(self):
        # SentimentReport.overall_score is ge=0.0, le=10.0.
        report = SentimentReport.model_validate(synth(SentimentReport.model_json_schema()))
        self.assertGreaterEqual(report.overall_score, 0.0)
        self.assertLessEqual(report.overall_score, 10.0)

    def test_enum_prefers_neutral_member(self):
        # A synthetic run must not render as a directional call.
        self.assertEqual(
            synth({"enum": ["Buy", "Overweight", "Hold", "Underweight", "Sell"]}),
            "Hold",
        )
        self.assertEqual(synth({"enum": ["Bullish", "Neutral", "Bearish"]}), "Neutral")

    def test_enum_without_neutral_falls_back_to_first(self):
        self.assertEqual(synth({"enum": ["alpha", "beta"]}), "alpha")

    def test_nullable_field_becomes_null(self):
        # float | None -> null, so the harness never invents a price target.
        self.assertIsNone(synth({"anyOf": [{"type": "number"}, {"type": "null"}]}))
        proposal = TraderProposal.model_validate(synth(TraderProposal.model_json_schema()))
        self.assertIsNone(proposal.entry_price)
        self.assertIsNone(proposal.stop_loss)

    def test_ref_is_resolved(self):
        schema = {
            "type": "object",
            "properties": {"rating": {"$ref": "#/$defs/R"}},
            "$defs": {"R": {"enum": ["Buy", "Hold"]}},
        }
        self.assertEqual(synth(schema), {"rating": "Hold"})


class TestStubReplies(unittest.TestCase):
    """The three request shapes the pipeline actually sends."""

    _TOOL = {
        "type": "function",
        "function": {
            "name": "get_stock_data",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string"}},
            },
        },
    }

    def test_tools_without_prior_tool_message_emits_tool_call(self):
        message, finish = build_reply(
            {"messages": [{"role": "user", "content": "hi"}], "tools": [self._TOOL]}
        )
        self.assertEqual(finish, "tool_calls")
        self.assertIsNone(message["content"])
        call = message["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_stock_data")
        self.assertIn("symbol", json.loads(call["function"]["arguments"]))

    def test_exhausted_tools_end_the_loop_with_text(self):
        # Without a text turn the analyst's ToolNode loop would never terminate.
        second = {
            "type": "function",
            "function": {"name": "get_indicators", "parameters": {"type": "object"}},
        }
        message, finish = build_reply(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": None, "tool_calls": []},
                    {"role": "tool", "content": "data"},
                    {"role": "tool", "content": "data"},
                ],
                "tools": [self._TOOL, second],
            }
        )
        self.assertEqual(finish, "stop")
        self.assertNotIn("tool_calls", message)
        self.assertIn("SYNTHETIC", message["content"])

    def test_json_schema_response_format_returns_json_content(self):
        message, finish = build_reply(
            {
                "messages": [],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "schema": {
                            "type": "object",
                            "properties": {"n": {"type": "integer"}},
                        }
                    },
                },
            }
        )
        self.assertEqual(finish, "stop")
        self.assertEqual(json.loads(message["content"]), {"n": 0})

    def test_forced_tool_choice_is_honoured(self):
        other = {
            "type": "function",
            "function": {"name": "get_news", "parameters": {"type": "object"}},
        }
        message, _ = build_reply(
            {
                "messages": [],
                "tools": [self._TOOL, other],
                "tool_choice": {"type": "function", "function": {"name": "get_news"}},
            }
        )
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "get_news")

    def test_every_bound_tool_is_called_before_the_loop_ends(self):
        # Answering only tools[0] left get_indicators and the verification
        # snapshot dead code, so the harness passed while exercising almost
        # none of the data layer.
        names = ["get_stock_data", "get_indicators", "get_verified_market_snapshot"]
        tools = [
            {"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
            for n in names
        ]
        called = []
        for rounds in range(len(names)):
            history = [{"role": "user", "content": "hi"}]
            history += [{"role": "tool", "content": "data"}] * rounds
            message, finish = build_reply({"messages": history, "tools": tools})
            self.assertEqual(finish, "tool_calls")
            called.append(message["tool_calls"][0]["function"]["name"])
        self.assertEqual(called, names)

        # One more round than there are tools terminates with text.
        history = [{"role": "user", "content": "hi"}]
        history += [{"role": "tool", "content": "data"}] * len(names)
        message, finish = build_reply({"messages": history, "tools": tools})
        self.assertEqual(finish, "stop")
        self.assertNotIn("tool_calls", message)

    def test_single_bound_tool_always_answers(self):
        # Structured output binds exactly one tool and is one-shot, so it must
        # be answered even when tool messages from an earlier node are in state.
        tool = {
            "type": "function",
            "function": {
                "name": "PortfolioDecision",
                "parameters": PortfolioDecision.model_json_schema(),
            },
        }
        message, finish = build_reply(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "tool", "content": "data"},
                ],
                "tools": [tool],
            }
        )
        self.assertEqual(finish, "tool_calls")
        args = json.loads(message["tool_calls"][0]["function"]["arguments"])
        PortfolioDecision.model_validate(args)

    def test_plain_request_returns_labelled_text(self):
        message, finish = build_reply({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(finish, "stop")
        self.assertIn("SYNTHETIC", message["content"])


class TestArgumentHints(unittest.TestCase):
    """Synthesized tool arguments must be values the real tools can parse."""

    def setUp(self):
        self._saved = dict(ARG_HINTS)
        configure_stub(ticker="BTC-USD", curr_date="2026-07-26")

    def tearDown(self):
        ARG_HINTS.clear()
        ARG_HINTS.update(self._saved)

    def test_indicator_tool_receives_a_usable_symbol_and_date(self):
        # Placeholder prose in curr_date makes get_indicators raise instead of
        # reading the seeded cache — the failure D1 was about.
        args = synth(get_indicators.args_schema.model_json_schema(), tool="get_indicators")
        self.assertEqual(args["symbol"], "BTC-USD")
        self.assertEqual(args["curr_date"], "2026-07-26")
        self.assertEqual(args["indicator"], "rsi")
        pd.to_datetime(args["curr_date"])

    def test_per_tool_hint_overrides_the_shared_one(self):
        # "indicator" means an OHLCV statistic to one tool and a FRED series
        # to another.
        macro = synth(
            get_macro_indicators.args_schema.model_json_schema(),
            tool="get_macro_indicators",
        )
        self.assertEqual(macro["indicator"], "cpi")

    def test_hint_is_ignored_when_it_would_violate_an_enum(self):
        self.assertEqual(
            synth({"enum": ["Hold", "Buy"]}, name="symbol"),
            "Hold",
        )

    def test_hints_do_not_leak_into_output_schemas(self):
        # The structured schemas have no parameter named like a tool argument,
        # but pin it: a hint bleeding into a report field would be silent.
        PortfolioDecision.model_validate(synth(PortfolioDecision.model_json_schema()))


class TestNoNetworkGuard(unittest.TestCase):
    def test_guard_turns_a_cache_miss_into_an_explanatory_error(self):
        from tradingagents.dataflows import stockstats_utils, y_finance

        saved = (stockstats_utils.yf, y_finance.yf)
        try:
            assert_no_network()
            with self.assertRaises(AssertionError) as ctx:
                stockstats_utils.yf.download("BTC-USD")
            self.assertIn("cache was missed", str(ctx.exception))
        finally:
            stockstats_utils.yf, y_finance.yf = saved


class TestOfflineVendorRegistration(unittest.TestCase):
    def test_overridden_methods_still_exist_in_the_registry(self):
        # Guards against a rename in interface.py silently reintroducing a
        # network call into the "offline" path.
        from tradingagents.dataflows import interface

        for method in OFFLINE_IMPLS:
            self.assertIn(method, interface.VENDOR_METHODS)

    def test_configured_categories_are_real_categories(self):
        from tradingagents.dataflows.interface import TOOLS_CATEGORIES

        self.assertEqual(set(OFFLINE_VENDORS), set(TOOLS_CATEGORIES))

    def test_indicators_stay_on_the_cache_backed_vendor(self):
        # get_indicators is deliberately NOT overridden: its yfinance impl reads
        # through load_ohlcv, so the seeded cache serves it without egress.
        self.assertEqual(OFFLINE_VENDORS["technical_indicators"], "yfinance")
        self.assertNotIn("get_indicators", OFFLINE_IMPLS)

    def test_offline_impls_tolerate_any_signature(self):
        # route_to_vendor forwards each tool's own arguments positionally.
        for method, impl in OFFLINE_IMPLS.items():
            with self.subTest(method=method):
                out = impl("BTC-USD", "2026-01-01", "2026-01-31")
                self.assertIsInstance(out, str)
                self.assertIn("SYNTHETIC", out)


class TestSeededCacheServesTheRealCode(unittest.TestCase):
    """The point of seeding the cache: real indicator code, no network.

    This is the regression test for D1 — the harness previously reported
    success while never reaching any of this.
    """

    def setUp(self):
        from tradingagents.dataflows import stockstats_utils, y_finance
        from tradingagents.dataflows.config import get_config, set_config

        self._saved_yf = (stockstats_utils.yf, y_finance.yf)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

        config = get_config()
        config["data_cache_dir"] = self._tmp.name
        set_config(config)

        self.date = (pd.Timestamp.today().normalize() - pd.Timedelta(days=1)).strftime(
            "%Y-%m-%d"
        )
        seed_ohlcv_cache("BTC-USD", self._tmp.name, build_fixture_ohlcv("BTC-USD"))
        register_offline_vendor()
        assert_no_network()

    def tearDown(self):
        from tradingagents.dataflows import stockstats_utils, y_finance

        stockstats_utils.yf, y_finance.yf = self._saved_yf

    def test_seeded_file_lands_where_load_ohlcv_looks(self):
        from tradingagents.dataflows.stockstats_utils import load_ohlcv

        frame = load_ohlcv("BTC-USD", self.date)
        self.assertFalse(frame.empty)
        self.assertIn("Close", frame.columns)
        self.assertEqual(len(list(Path(self._tmp.name).glob("*.csv"))), 1)

    def test_indicators_route_through_the_cache_without_network(self):
        from tradingagents.dataflows.interface import route_to_vendor

        out = route_to_vendor("get_indicators", "BTC-USD", "rsi", self.date, 10)
        self.assertIsInstance(out, str)
        self.assertNotIn("DATA_UNAVAILABLE", out)

    def test_verification_snapshot_renders_from_the_cache(self):
        from tradingagents.dataflows.market_data_validator import (
            build_verified_market_snapshot,
        )

        # Not in VENDOR_METHODS, so the cache is the only way it can work.
        snapshot = build_verified_market_snapshot("BTC-USD", self.date, 5)
        self.assertIn("Close", snapshot)
        self.assertIn("rsi", snapshot)


class TestFixtureData(unittest.TestCase):
    def test_fixture_is_deterministic(self):
        first = build_fixture_ohlcv("BTC-USD", days=40)
        second = build_fixture_ohlcv("BTC-USD", days=40)
        self.assertTrue(first.equals(second))

    def test_fixture_differs_per_symbol(self):
        btc = build_fixture_ohlcv("BTC-USD", days=40)
        eth = build_fixture_ohlcv("ETH-USD", days=40)
        self.assertNotEqual(btc["Close"].iloc[0], eth["Close"].iloc[0])

    def test_fixture_has_the_columns_load_ohlcv_expects(self):
        frame = build_fixture_ohlcv("BTC-USD", days=40)
        for column in ("Date", "Open", "High", "Low", "Close", "Volume"):
            self.assertIn(column, frame.columns)

    def test_fixture_rows_are_internally_consistent(self):
        frame = build_fixture_ohlcv("BTC-USD", days=120)
        self.assertTrue((frame["High"] >= frame["Low"]).all())
        self.assertTrue((frame["High"] >= frame["Close"]).all())
        self.assertTrue((frame["Low"] <= frame["Close"]).all())

    def test_fixture_stops_before_today(self):
        # load_ohlcv's same-day TTL would force a refetch (i.e. network) if the
        # harness asked for a date the fixture treats as current.
        import pandas as pd

        frame = build_fixture_ohlcv("BTC-USD", days=40)
        self.assertLess(
            pd.to_datetime(frame["Date"].max()).date(), pd.Timestamp.today().date()
        )


if __name__ == "__main__":
    unittest.main()
