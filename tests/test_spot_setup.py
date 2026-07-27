"""Tests for the deterministic spot-buy setup.

Every number a setup reports is arithmetic on OHLCV rows, so these pin the
arithmetic and — more importantly — the guards: no setup without a buy-side
decision, and no setup whose stop sits at or above the entry.
"""

import tempfile
import unittest

import pandas as pd

from scripts.offline_demo import build_fixture_ohlcv, seed_ohlcv_cache
from tradingagents.spot_setup import (
    BUY_SIDE_RATINGS,
    STOP_ATR_BUFFER,
    TARGET_R_MULTIPLES,
    build_spot_setup,
    render_spot_setup_markdown,
)


class _SeededCache(unittest.TestCase):
    """Base fixture: a populated OHLCV cache pointed at a temp dir."""

    def setUp(self):
        from tradingagents.dataflows.config import get_config, set_config

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        config = get_config()
        config["data_cache_dir"] = self._tmp.name
        set_config(config)
        self.date = (pd.Timestamp.today().normalize() - pd.Timedelta(days=1)).strftime(
            "%Y-%m-%d"
        )
        seed_ohlcv_cache("BTC-USD", self._tmp.name, build_fixture_ohlcv("BTC-USD"))


class TestGating(_SeededCache):
    def test_non_buy_ratings_produce_no_setup(self):
        for rating in ("Hold", "Sell", "Underweight", ""):
            with self.subTest(rating=rating):
                setup = build_spot_setup("BTC-USD", self.date, rating)
                self.assertFalse(setup.applicable)
                self.assertIsNone(setup.entry)
                self.assertTrue(setup.reason)

    def test_buy_side_ratings_produce_a_setup(self):
        for rating in BUY_SIDE_RATINGS:
            with self.subTest(rating=rating):
                setup = build_spot_setup("BTC-USD", self.date, rating.capitalize())
                self.assertTrue(setup.applicable)

    def test_rating_match_is_case_insensitive(self):
        self.assertTrue(build_spot_setup("BTC-USD", self.date, "bUy").applicable)

    def test_missing_price_data_degrades_instead_of_raising(self):
        setup = build_spot_setup("NOSUCHTICKER-USD", self.date, "Buy")
        self.assertFalse(setup.applicable)
        self.assertIn("unavailable", setup.reason.lower())


class TestArithmetic(_SeededCache):
    def setUp(self):
        super().setUp()
        self.setup = build_spot_setup("BTC-USD", self.date, "Buy")

    def test_stop_is_below_entry_and_risk_is_positive(self):
        self.assertLess(self.setup.stop, self.setup.entry)
        self.assertGreater(self.setup.risk_per_unit, 0)

    def test_entry_is_the_latest_close(self):
        self.assertEqual(self.setup.entry, self.setup.close)

    def test_stop_sits_below_the_swing_low_by_an_atr_buffer(self):
        expected = self.setup.swing_low - STOP_ATR_BUFFER * self.setup.atr
        self.assertAlmostEqual(self.setup.stop, expected, places=2)

    def test_targets_are_r_multiples_of_the_risk(self):
        by_label = {t.label: t for t in self.setup.targets}
        for multiple in TARGET_R_MULTIPLES:
            target = by_label[f"{multiple:g}R"]
            expected = self.setup.entry + multiple * self.setup.risk_per_unit
            self.assertAlmostEqual(target.price, expected, places=2)

    def test_position_size_spends_exactly_the_risk_budget(self):
        expected_units = (self.setup.capital * self.setup.risk_pct) / self.setup.risk_per_unit
        self.assertAlmostEqual(self.setup.units, expected_units, places=4)
        self.assertAlmostEqual(self.setup.max_loss, self.setup.capital * self.setup.risk_pct, places=2)

    def test_stop_distance_percentage_matches_the_levels(self):
        expected = 100 * (self.setup.entry - self.setup.stop) / self.setup.entry
        self.assertAlmostEqual(self.setup.stop_pct, expected, places=2)

    def test_risk_budget_is_configurable(self):
        doubled = build_spot_setup("BTC-USD", self.date, "Buy", capital=20_000, risk_pct=0.02)
        self.assertAlmostEqual(doubled.max_loss, 400.0, places=2)
        self.assertGreater(doubled.units, self.setup.units)

    def test_lookback_window_changes_the_structural_stop(self):
        wide = build_spot_setup("BTC-USD", self.date, "Buy", lookback_sessions=120)
        self.assertLessEqual(wide.swing_low, self.setup.swing_low)


class TestRendering(_SeededCache):
    def test_applicable_setup_renders_every_level(self):
        setup = build_spot_setup("BTC-USD", self.date, "Buy")
        out = render_spot_setup_markdown(setup)
        self.assertIn("Spot buy setup", out)
        self.assertIn(str(setup.entry), out)
        self.assertIn(str(setup.stop), out)
        for target in setup.targets:
            self.assertIn(str(target.price), out)

    def test_non_applicable_setup_renders_the_reason_and_no_levels(self):
        out = render_spot_setup_markdown(build_spot_setup("BTC-USD", self.date, "Hold"))
        self.assertIn("No setup", out)
        self.assertIn("Hold", out)
        self.assertNotIn("Entry (spot", out)

    def test_render_carries_the_not_advice_note(self):
        out = render_spot_setup_markdown(build_spot_setup("BTC-USD", self.date, "Buy"))
        self.assertIn("not advice", out)


if __name__ == "__main__":
    unittest.main()
