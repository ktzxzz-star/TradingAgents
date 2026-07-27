"""Run the full agent graph for a ticker with NO API keys and NO network.

    python scripts/offline_demo.py                 # BTC-USD
    python scripts/offline_demo.py --ticker ETH-USD --asset-type crypto

WHAT THIS IS FOR
----------------
Every LLM provider needs a key, and every market-data vendor needs network, so
there is normally no way to see the pipeline end to end without both. This
script substitutes both at the framework's own extension points and runs
``TradingAgentsGraph.propagate`` to completion.

WHAT THIS IS NOT
----------------
NOT ANALYSIS. The LLM is a stub that returns fixed placeholder text and
schema-derived values; the prices are a deterministic synthetic series that has
nothing to do with the real market. The only thing a green run proves is that
the plumbing is intact. Do not read the report as a view on any asset.

HOW THE SUBSTITUTION WORKS — both are seams the framework already has, so no
library code is modified:

1. LLM: the ``openai_compatible`` provider is keyless by design
   (``key_optional=True`` in ``OPENAI_COMPATIBLE_PROVIDERS``). Point
   ``backend_url`` at the local stub from ``scripts/offline_llm_stub.py``.

2. Prices/indicators: ``load_ohlcv`` serves a per-symbol CSV from
   ``config["data_cache_dir"]`` and only refetches when the requested date is
   today (``_needs_same_day_refresh``). Seeding that file and asking for a past
   date is a pure cache hit — so the real indicator and verification code runs,
   just over fixture rows. ``get_verified_market_snapshot`` is not in
   ``VENDOR_METHODS`` at all, so the cache is the only way to reach it offline.

3. Everything else (raw OHLCV report, news, fundamentals, macro, prediction
   markets): registered as an ``offline`` vendor in ``VENDOR_METHODS`` and
   selected via ``data_vendors``, which is the documented way to add a vendor.

4. The sentiment analyst pre-fetches StockTwits/Reddit directly rather than
   through the vendor registry. Those already degrade to a placeholder without
   network, but they are replaced here so a run is fast and deterministic.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.offline_llm_stub import (  # noqa: E402
    MARKER,
    configure as configure_stub,  # noqa: E402
    serve,
    set_enum_bias,
)

BANNER = "=" * 78


def build_fixture_ohlcv(symbol: str, days: int = 900) -> pd.DataFrame:
    """A deterministic OHLCV series. Same input -> same rows, no RNG, no network.

    Shaped like a plausible price path only so indicator maths (RSI, MACD,
    Bollinger) has something non-degenerate to chew on. The levels are
    arbitrary — a closed-form wobble around a constant, seeded off the symbol
    so different tickers differ. These are not prices.
    """
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end, periods=days, freq="D")

    base = 100.0 + (sum(ord(c) for c in symbol) % 50)
    rows = []
    for i, date in enumerate(dates):
        # Two incommensurable sine terms plus a slow drift: deterministic, but
        # not periodic enough to make every indicator flat.
        wobble = math.sin(i / 17.0) * 6 + math.sin(i / 3.7) * 2.5
        close = base * (1 + i / (days * 4)) + wobble
        open_ = close - math.sin(i / 5.3) * 1.4
        high = max(open_, close) + abs(math.cos(i / 11.0)) * 1.9
        low = min(open_, close) - abs(math.sin(i / 13.0)) * 1.9
        rows.append(
            {
                "Date": date.strftime("%Y-%m-%d"),
                "Open": round(open_, 2),
                "High": round(high, 2),
                "Low": round(low, 2),
                "Close": round(close, 2),
                "Volume": 1_000_000 + (i * 7_919) % 500_000,
            }
        )
    return pd.DataFrame(rows)


def seed_ohlcv_cache(symbol: str, cache_dir: str, frame: pd.DataFrame) -> Path:
    """Write the fixture where ``load_ohlcv`` will find it.

    The filename is derived exactly as ``load_ohlcv`` derives it — canonical
    symbol, 5-year window ending tomorrow — because a mismatch is a silent cache
    miss and a silent cache miss means a network call.
    """
    from tradingagents.dataflows.symbol_utils import normalize_symbol
    from tradingagents.dataflows.utils import safe_ticker_component

    canonical = normalize_symbol(symbol)
    safe_symbol = safe_ticker_component(canonical)
    today = pd.Timestamp.today()
    start_str = (today - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    end_str = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    os.makedirs(cache_dir, exist_ok=True)
    path = Path(cache_dir) / f"{safe_symbol}-YFin-data-{start_str}-{end_str}.csv"
    frame.to_csv(path, index=False, encoding="utf-8")
    return path


def _offline_ohlcv_report(symbol, start_date, end_date, *_args, **_kwargs) -> str:
    """Stand-in for ``get_stock_data``, which has no cache and always hits the
    network. Formats the same fixture rows the cache path serves."""
    frame = build_fixture_ohlcv(str(symbol))
    window = frame[(frame["Date"] >= str(start_date)) & (frame["Date"] <= str(end_date))]
    if window.empty:
        window = frame.tail(30)
    return (
        f"{MARKER}\n"
        f"## Fixture OHLCV for {symbol} ({start_date} to {end_date})\n\n"
        + window.to_csv(index=False)
    )


def _offline_text(label: str):
    """A vendor impl that returns a labelled placeholder for any signature."""

    def impl(*_args, **_kwargs) -> str:
        return (
            f"{MARKER}\n"
            f"No {label} is available in offline mode. This placeholder stands in "
            f"for the vendor response so the pipeline has well-formed input; it "
            f"carries no information about the asset."
        )

    return impl


# Which stand-in serves which registry method. ``get_indicators`` is absent on
# purpose: its yfinance impl reads through ``load_ohlcv``, so the seeded cache
# already makes the real implementation work offline.
OFFLINE_IMPLS = {
    "get_stock_data": _offline_ohlcv_report,
    "get_news": _offline_text("ticker news"),
    "get_global_news": _offline_text("macro news"),
    "get_fundamentals": _offline_text("fundamental data"),
    "get_balance_sheet": _offline_text("balance sheet"),
    "get_cashflow": _offline_text("cash-flow statement"),
    "get_income_statement": _offline_text("income statement"),
    "get_insider_transactions": _offline_text("insider transaction data"),
    "get_macro_indicators": _offline_text("macro indicator data"),
    "get_prediction_markets": _offline_text("prediction-market data"),
}

# technical_indicators stays on yfinance: cache-backed, so no egress.
OFFLINE_VENDORS = {
    "core_stock_apis": "offline",
    "technical_indicators": "yfinance",
    "fundamental_data": "offline",
    "news_data": "offline",
    "macro_data": "offline",
    "prediction_markets": "offline",
}


def register_offline_vendor() -> None:
    """Add the ``offline`` vendor to the registry ``route_to_vendor`` consults."""
    from tradingagents.dataflows import interface

    for method, impl in OFFLINE_IMPLS.items():
        if method not in interface.VENDOR_METHODS:
            raise RuntimeError(
                f"{method!r} is no longer in VENDOR_METHODS — this harness needs updating"
            )
        interface.VENDOR_METHODS[method]["offline"] = impl
    if "offline" not in interface.VENDOR_LIST:
        interface.VENDOR_LIST.append("offline")


class _FixtureTicker:
    """Enough of ``yfinance.Ticker`` for the realized-return lookup.

    ``_get_returns`` indexes ``["Close"]`` positionally over the returned frame,
    so any frame with a Close column and a couple of rows satisfies it.
    """

    def __init__(self, symbol: str):
        self._symbol = str(symbol)

    def history(self, *_args, **_kwargs) -> pd.DataFrame:
        frame = build_fixture_ohlcv(self._symbol, days=60)
        return frame.set_index(pd.to_datetime(frame["Date"]))[
            ["Open", "High", "Low", "Close", "Volume"]
        ]

    @property
    def info(self) -> dict:
        return {}


class _FixtureYF:
    """Module stand-in for the ``yf`` name bound inside ``trading_graph``."""

    Ticker = _FixtureTicker


class _NoNetworkYF:
    """Turns a silent cache miss into an immediate, explanatory failure.

    Without this, any drift in ``load_ohlcv``'s filename formula — or a run that
    crosses local midnight between seeding and reading — falls through to
    ``yf.download`` and the harness hangs on a proxy timeout before reporting a
    confusing ``NoMarketDataError``.
    """

    def __getattr__(self, name: str):
        raise AssertionError(
            f"offline harness: yfinance.{name} was reached, so the OHLCV cache "
            "was missed or a fetcher is unpatched. Re-run with --allow-network "
            "to see the underlying vendor error."
        )


def assert_no_network() -> None:
    """Fail fast if anything tries to price an instrument for real.

    Only the yfinance seam is guarded. A ``socket.connect`` hook would catch the
    ``requests``-based fetchers but *not* yfinance, which reaches libcurl via
    ``curl_cffi`` below the Python socket layer — so this sentinel is the
    load-bearing check.
    """
    from tradingagents.dataflows import stockstats_utils, y_finance

    stockstats_utils.yf = _NoNetworkYF()
    y_finance.yf = _NoNetworkYF()


def patch_direct_fetchers(ticker: str) -> None:
    """Replace the data access that bypasses the vendor registry.

    Three call sites reach the network outside ``route_to_vendor``. All three
    fail open, so the run completes without these patches — but only after each
    HTTP attempt is made and times out, which makes the run slow, and makes the
    "no network" claim in the banner untrue. The sentiment analyst imports its
    fetchers by name, so bindings are replaced in *its* module namespace rather
    than in the dataflows modules.
    """
    from tradingagents.agents.analysts import sentiment_analyst
    from tradingagents.graph import trading_graph

    placeholder = (
        f"{MARKER} No social posts are fetched in offline mode; "
        "this placeholder carries no sentiment signal."
    )
    sentiment_analyst.fetch_stocktwits_messages = lambda *a, **k: placeholder
    sentiment_analyst.fetch_reddit_posts = lambda *a, **k: placeholder

    # Resolves identity via yf.Ticker(...).info, failing open to {}.
    trading_graph.resolve_instrument_identity = lambda _t: {
        "company_name": f"{ticker} (fixture identity — offline harness)",
    }

    # The memory log's outcome resolution prices the ticker and its benchmark to
    # compute realized alpha for pending entries from earlier runs.
    trading_graph.yf = _FixtureYF()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="BTC-USD")
    parser.add_argument(
        "--asset-type",
        default=None,
        help="stock or crypto; auto-detected from the ticker when omitted",
    )
    parser.add_argument(
        "--date",
        default=None,
        help=(
            "trade date, YYYY-MM-DD. Must be in the past: a same-day request "
            "triggers the cache TTL refresh and therefore a network call. "
            "Defaults to yesterday."
        ),
    )
    parser.add_argument(
        "--home",
        default=None,
        help=(
            "directory for this harness's cache, reports and decision log "
            "(default: <configured cache parent>/offline-harness). Kept separate "
            "from the real one so synthetic decisions never become the past "
            "context of a later real run."
        ),
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="override just the report tree location",
    )
    parser.add_argument(
        "--html",
        default=None,
        help="where to write the HTML report (default: under the results dir)",
    )
    parser.add_argument(
        "--stub-bias",
        choices=("neutral", "buy"),
        default="neutral",
        help=(
            "which enum members the stub picks. 'neutral' (default) keeps a "
            "synthetic run from reading as a directional call; 'buy' produces a "
            "buy-side decision so the spot-setup section renders."
        ),
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help=(
            "drop the guard that fails the run when yfinance is reached. Only "
            "useful for debugging a cache miss."
        ),
    )
    args = parser.parse_args()

    from cli.utils import detect_asset_type, normalize_ticker_symbol
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.reporting_html import build_report_context, write_html_report

    ticker = normalize_ticker_symbol(args.ticker)
    asset_type = args.asset_type or detect_asset_type(ticker).value
    trade_date = args.date or (
        pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    if pd.to_datetime(trade_date).date() >= pd.Timestamp.today().date():
        parser.error(
            f"--date must be in the past (got {trade_date}); a current-day "
            "request expires the OHLCV cache and forces a network fetch."
        )

    print(BANNER)
    print(f"{MARKER}")
    print("Offline harness — synthetic LLM, synthetic prices, no keys, no network.")
    print("This validates the pipeline. It is NOT analysis of any asset.")
    print(BANNER)
    print(f"Ticker (normalized): {args.ticker} -> {ticker}")
    print(f"Asset type:          {asset_type}")
    print(f"Trade date:          {trade_date}")

    configure_stub(ticker=ticker, curr_date=trade_date)
    set_enum_bias(args.stub_bias)
    print(f"Stub bias:           {args.stub_bias}")
    server, base_url = serve(port=0)
    print(f"Stub LLM:            {base_url}")

    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "openai_compatible"
    config["backend_url"] = base_url
    config["deep_think_llm"] = "offline-stub"
    config["quick_think_llm"] = "offline-stub"
    config["data_vendors"] = dict(OFFLINE_VENDORS)
    # One round each: the stub returns the same placeholder every time, so
    # extra rounds add wall-clock without exercising anything new.
    config["max_debate_rounds"] = 1
    config["max_risk_discuss_rounds"] = 1

    # Everything this run writes goes under its own root. The decision log
    # especially: TradingAgentsGraph feeds past entries back into the Portfolio
    # Manager's prompt, so a synthetic "Hold" left in the real log would later
    # be quoted to a real run as genuine history.
    home = Path(args.home) if args.home else Path(config["data_cache_dir"]).parent / "offline-harness"
    config["data_cache_dir"] = str(home / "cache")
    config["results_dir"] = args.results_dir or str(home / "logs")
    config["memory_log_path"] = str(home / "memory" / "trading_memory.md")
    print(f"Harness home:        {home}")
    print(f"Decision log:        {config['memory_log_path']}")
    print(f"Reports:             {config['results_dir']}")

    register_offline_vendor()
    patch_direct_fetchers(ticker)

    cache_path = seed_ohlcv_cache(ticker, config["data_cache_dir"], build_fixture_ohlcv(ticker))
    print(f"Seeded OHLCV cache:  {cache_path}")

    if not args.allow_network:
        assert_no_network()

    # Crypto has no filings, so the framework drops the fundamentals analyst
    # (cli.utils.filter_analysts_for_asset_type); mirror that here.
    analysts = ("market", "social", "news")
    if asset_type != "crypto":
        analysts = analysts + ("fundamentals",)
    print(f"Analysts:            {', '.join(analysts)}")
    print(BANNER)

    try:
        graph = TradingAgentsGraph(
            selected_analysts=analysts, debug=False, config=config
        )
        final_state, decision = graph.propagate(ticker, trade_date, asset_type=asset_type)
    finally:
        server.shutdown()

    html_path = Path(args.html) if args.html else Path(config["results_dir"]) / (
        f"{ticker}_{trade_date}_offline.html"
    )
    context = build_report_context(
        final_state,
        ticker,
        trade_date,
        synthetic=True,
        synthetic_note=(
            " The language model is a local stub returning fixed placeholder text, "
            "and the price history is a deterministic fixture series with no "
            "relationship to any market. Levels below are real arithmetic on those "
            "fixture prices. Nothing here describes the actual asset."
        ),
    )
    write_html_report(final_state, context, html_path)
    report_tree = graph.save_reports(final_state, ticker)

    sections = [
        ("Market report", "market_report"),
        ("Sentiment report", "sentiment_report"),
        ("News report", "news_report"),
        ("Investment plan (Research Manager)", "investment_plan"),
        ("Trader proposal", "trader_investment_plan"),
        ("Final decision (Portfolio Manager)", "final_trade_decision"),
    ]
    produced = 0
    for title, key in sections:
        body = final_state.get(key)
        if not body:
            print(f"\n--- {title}: MISSING ---")
            continue
        produced += 1
        print(f"\n{BANNER}\n{title}\n{BANNER}")
        text = str(body)
        print(text if len(text) <= 1200 else text[:1200] + "\n… [truncated]")

    print(f"\n{BANNER}")
    print(f"{MARKER}")
    print(f"Processed signal: {decision}")
    print(f"HTML report:      {html_path}")
    print(f"Report tree:      {report_tree.parent}")
    print(f"Sections produced: {produced}/{len(sections)}")
    print("Reminder: synthetic LLM + synthetic prices. Plumbing check only.")
    print(BANNER)
    return 0 if produced == len(sections) else 1


if __name__ == "__main__":
    raise SystemExit(main())
