"""CLI symbol validation/classification must agree with the data path.

Regressions for #980 (validation rejected GC=F), #981 (BTCUSD misclassified as
stock), #982 (BTC-USDT accepted but unpriceable on Yahoo).
"""
import pytest

from cli.models import AssetType
from cli.utils import detect_asset_type, is_valid_ticker_input, normalize_ticker_symbol
from tradingagents.dataflows.symbol_utils import normalize_symbol
from tradingagents.dataflows.utils import safe_ticker_component


# --- #982: stablecoin-quoted crypto normalizes to Yahoo's -USD pair ---
@pytest.mark.parametrize("raw,expected", [
    ("BTCUSD", "BTC-USD"),
    ("BTCUSDT", "BTC-USD"),
    ("BTC-USDT", "BTC-USD"),
    ("BTC-USDC", "BTC-USD"),
    ("ethusdt", "ETH-USD"),
    # exchange pair notation (ETH/USDT is how every venue but Yahoo writes it)
    ("ETH/USDT", "ETH-USD"),
    ("eth/usd", "ETH-USD"),
    ("BTC/USDC", "BTC-USD"),
    ("EUR/USD", "EURUSD=X"),
    # non-crypto must be untouched
    ("AAPL", "AAPL"),
    ("GC=F", "GC=F"),
    ("600519.SS", "600519.SS"),
    ("EURUSD", "EURUSD=X"),
])
def test_normalize_symbol_crypto_and_passthrough(raw, expected):
    assert normalize_symbol(raw) == expected


# --- #980: validation accepts Yahoo futures/forex symbols ---
@pytest.mark.parametrize("value,ok", [
    ("GC=F", True),
    ("EURUSD=X", True),
    ("AAPL", True),
    ("0700.HK", True),
    ("^GSPC", True),
    ("", True),                 # empty -> defaults to SPY downstream
    ("bad symbol!", False),     # space + '!' rejected
    ("A" * 40, False),          # too long
    # slash pairs accepted only when normalization resolves the separator
    ("ETH/USDT", True),
    ("eth/usd", True),
    ("EUR/USD", True),
    ("AB/CD", False),           # not a known instrument -> slash survives
    ("BRK/B", False),           # share class, not a pair
    ("a/b", False),
    ("../etc", False),          # traversal attempt stays rejected
])
def test_ticker_input_validation(value, ok):
    assert is_valid_ticker_input(value) is ok


def test_accepted_slash_input_reaches_pipeline_without_a_separator():
    """Whatever the validator accepts must be path-safe once normalized —
    ``get_ticker`` normalizes right after validating, and the result is
    interpolated into cache/checkpoint/results paths."""
    for raw in ("ETH/USDT", "eth/usd", "BTC/USDC", "EUR/USD", "XAU/USD"):
        assert is_valid_ticker_input(raw)
        canonical = normalize_ticker_symbol(raw)
        assert "/" not in canonical
        assert safe_ticker_component(canonical) == canonical


# --- #981/#982: asset-type classified on the canonical symbol ---
@pytest.mark.parametrize("raw,expected", [
    ("BTCUSD", AssetType.CRYPTO),
    ("BTC-USDT", AssetType.CRYPTO),
    ("BTC-USD", AssetType.CRYPTO),
    ("ETHUSD", AssetType.CRYPTO),
    ("ETH/USDT", AssetType.CRYPTO),
    ("eth/usd", AssetType.CRYPTO),
    ("AAPL", AssetType.STOCK),
    ("GC=F", AssetType.STOCK),
    ("600519.SS", AssetType.STOCK),
])
def test_detect_asset_type(raw, expected):
    assert detect_asset_type(raw) == expected


def test_cli_normalize_delegates_to_data_layer():
    # CLI must produce the same canonical symbol the data path will price.
    for raw in ("XAUUSD", "BTCUSD", "btc-usdt", "ETH/USDT", "AAPL"):
        assert normalize_ticker_symbol(raw) == normalize_symbol(raw)
