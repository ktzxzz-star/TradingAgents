"""Deterministic spot-buy setup derived from verified OHLCV.

The agents produce prose and a 5-tier rating; neither gives an executable spot
plan, and the optional ``entry_price`` / ``stop_loss`` fields on
:class:`~tradingagents.agents.schemas.TraderProposal` are whatever the model
chose to write — frequently absent, occasionally invented. This module computes
the levels instead, from the same verified price rows
``market_data_validator`` uses, so every number in a setup traces back to a real
OHLCV row rather than to model output.

The rules, in full — there is nothing else to them:

* **Entry** is the latest verified close, i.e. buying spot at the market.
* **Stop** sits below recent structure: the lowest low of the lookback window,
  minus a half-ATR buffer so ordinary noise does not take it out. If that lands
  at or above entry (possible on a sharp down day), it falls back to
  ``entry - 2 x ATR``.
* **Targets** are R-multiples of the resulting risk, plus the lookback high as
  the first structural resistance.
* **Size** follows from risk, not conviction: ``units = capital x risk_pct /
  (entry - stop)``.

A setup is only produced for a buy-side decision. On Hold, Underweight or Sell
the result is marked not applicable with the reason, so a report can never show
a buy plan under a non-buy decision.

None of this is advice. It is arithmetic on price history, and it assumes the
stop is honoured — spot markets gap, and a stop does not guarantee a fill.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from stockstats import wrap

from tradingagents.dataflows.stockstats_utils import load_ohlcv

# Ratings that justify opening a long spot position.
BUY_SIDE_RATINGS = ("buy", "overweight")

# Half an ATR of slack under the swing low, so routine volatility does not
# trigger the stop.
STOP_ATR_BUFFER = 0.5

# Used only when structure gives no usable stop (swing low at or above entry).
FALLBACK_STOP_ATR_MULT = 2.0

DEFAULT_LOOKBACK_SESSIONS = 20
DEFAULT_RISK_PCT = 0.01
DEFAULT_CAPITAL = 10_000.0
TARGET_R_MULTIPLES = (1.0, 2.0, 3.0)


@dataclass(frozen=True)
class SpotTarget:
    label: str
    price: float
    r_multiple: float | None


@dataclass(frozen=True)
class SpotSetup:
    """A spot-buy plan, or an explanation of why there isn't one."""

    symbol: str
    as_of_date: str
    applicable: bool
    reason: str = ""
    rating: str = ""

    close: float | None = None
    atr: float | None = None
    swing_low: float | None = None
    swing_high: float | None = None
    lookback_sessions: int = DEFAULT_LOOKBACK_SESSIONS

    entry: float | None = None
    stop: float | None = None
    risk_per_unit: float | None = None
    stop_pct: float | None = None
    targets: tuple[SpotTarget, ...] = ()

    capital: float = DEFAULT_CAPITAL
    risk_pct: float = DEFAULT_RISK_PCT
    units: float | None = None
    notional: float | None = None
    max_loss: float | None = None
    resistance_reward_risk: float | None = None

    notes: tuple[str, ...] = field(default_factory=tuple)


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def _price_digits(price: float) -> int:
    """Decimal places to quote a price at, scaled to its magnitude.

    Two places is right for BTC-USD and equities but annihilates a sub-cent
    token, where the whole quote lives below the second decimal.
    """
    magnitude = abs(price)
    if magnitude >= 100:
        return 2
    if magnitude >= 1:
        return 4
    return 8


def _latest_atr(rows: pd.DataFrame) -> float | None:
    """ATR(14) from stockstats over the verified rows."""
    try:
        stock = wrap(rows.copy())
        stock["atr"]
        atr = float(stock.iloc[-1]["atr"])
    except Exception:  # noqa: BLE001 — a missing indicator must not sink the setup
        return None
    if not pd.notna(atr) or atr <= 0:
        return None
    return atr


def build_spot_setup(
    symbol: str,
    curr_date: str,
    rating: str,
    *,
    lookback_sessions: int = DEFAULT_LOOKBACK_SESSIONS,
    capital: float = DEFAULT_CAPITAL,
    risk_pct: float = DEFAULT_RISK_PCT,
) -> SpotSetup:
    """Compute the spot-buy setup for ``symbol`` as of ``curr_date``.

    ``rating`` is the run's 5-tier decision; anything outside
    :data:`BUY_SIDE_RATINGS` short-circuits to a non-applicable result. Price
    data comes from ``load_ohlcv``, so this is offline-safe wherever the OHLCV
    cache is populated.
    """
    normalized_rating = (rating or "").strip()
    if normalized_rating.lower() not in BUY_SIDE_RATINGS:
        return SpotSetup(
            symbol=symbol,
            as_of_date=curr_date,
            applicable=False,
            rating=normalized_rating or "Unknown",
            reason=(
                f"The run's decision is {normalized_rating or 'not a buy'}, so no "
                "long spot entry is proposed. Setups are only computed for a "
                f"{' or '.join(r.capitalize() for r in BUY_SIDE_RATINGS)} rating."
            ),
        )

    try:
        rows = load_ohlcv(symbol, curr_date)
    except Exception as exc:  # noqa: BLE001 — surface as a reason, not a crash
        return SpotSetup(
            symbol=symbol, as_of_date=curr_date, applicable=False,
            rating=normalized_rating,
            reason=f"Price data unavailable, so no levels can be derived: {exc}",
        )

    if rows is None or rows.empty or "Close" not in rows.columns:
        return SpotSetup(
            symbol=symbol, as_of_date=curr_date, applicable=False,
            rating=normalized_rating,
            reason="Price data unavailable, so no levels can be derived.",
        )

    rows = rows.copy()
    rows["Date"] = pd.to_datetime(rows["Date"], errors="coerce")
    rows = rows.dropna(subset=["Date"]).sort_values("Date")
    window = rows.tail(max(2, int(lookback_sessions)))

    close = float(rows.iloc[-1]["Close"])
    swing_low = float(window["Low"].min())
    swing_high = float(window["High"].max())
    atr = _latest_atr(rows)

    entry = close
    notes: list[str] = []

    if atr is None:
        stop = swing_low
        notes.append("ATR unavailable; the stop sits exactly at the lookback low.")
    else:
        stop = swing_low - STOP_ATR_BUFFER * atr

    if stop >= entry:
        if atr is None:
            return SpotSetup(
                symbol=symbol, as_of_date=curr_date, applicable=False,
                rating=normalized_rating, close=_round(close),
                reason=(
                    "No stop below the entry can be derived: price is at or "
                    "under the lookback low and ATR is unavailable."
                ),
            )
        stop = entry - FALLBACK_STOP_ATR_MULT * atr
        notes.append(
            "Price closed at or below the lookback low, so the structural stop "
            f"was unusable; fell back to entry - {FALLBACK_STOP_ATR_MULT:g} x ATR."
        )

    # Round entry and stop first, then derive everything from those figures, so
    # the numbers printed in a report reproduce by hand. Deriving size from full
    # precision while displaying rounded levels leaves a report whose own
    # arithmetic does not check out.
    digits = _price_digits(entry)
    entry = round(entry, digits)
    stop = round(stop, digits)
    risk_per_unit = round(entry - stop, digits)
    if risk_per_unit <= 0:
        return SpotSetup(
            symbol=symbol, as_of_date=curr_date, applicable=False,
            rating=normalized_rating, close=round(close, digits),
            reason=(
                "Entry and stop round to the same price, so risk is undefined "
                "at this instrument's quote precision."
            ),
        )

    targets = [
        SpotTarget(f"{m:g}R", round(entry + m * risk_per_unit, digits), m)
        for m in TARGET_R_MULTIPLES
    ]
    swing_high = round(swing_high, digits)
    if swing_high > entry:
        resistance_rr = (swing_high - entry) / risk_per_unit
        targets.append(
            SpotTarget(
                f"Lookback high ({lookback_sessions}d)",
                swing_high,
                round(resistance_rr, 2),
            )
        )
    else:
        resistance_rr = None
        notes.append(
            "Entry is at or above the lookback high, so there is no overhead "
            "resistance inside the window to target."
        )

    units = (capital * risk_pct) / risk_per_unit
    notional = units * entry
    if notional > capital:
        notes.append(
            "The risk-based size exceeds the stated capital, so the position is "
            "capital-capped rather than risk-capped; either widen capital or "
            "accept a smaller size than the risk budget allows."
        )

    return SpotSetup(
        symbol=symbol,
        as_of_date=curr_date,
        applicable=True,
        rating=normalized_rating,
        close=round(close, digits),
        atr=_round(atr, digits),
        swing_low=round(swing_low, digits),
        swing_high=swing_high,
        lookback_sessions=int(lookback_sessions),
        entry=entry,
        stop=stop,
        risk_per_unit=risk_per_unit,
        stop_pct=_round(100 * risk_per_unit / entry),
        targets=tuple(targets),
        capital=float(capital),
        risk_pct=float(risk_pct),
        units=_round(units, 6),
        notional=_round(notional),
        max_loss=_round(capital * risk_pct),
        resistance_reward_risk=_round(resistance_rr) if resistance_rr else None,
        notes=tuple(notes),
    )


def render_spot_setup_markdown(setup: SpotSetup) -> str:
    """Render a setup as markdown, for the on-disk report tree."""
    if not setup.applicable:
        return (
            f"## Spot buy setup — {setup.symbol}\n\n"
            f"**No setup.** {setup.reason}\n"
        )

    lines = [
        f"## Spot buy setup — {setup.symbol}",
        "",
        f"Decision: **{setup.rating}** · as of **{setup.as_of_date}** · "
        f"levels derived from verified OHLCV, not from model output.",
        "",
        "| Level | Price | Note |",
        "|---|---:|---|",
        f"| Entry (spot, at market) | {setup.entry} | latest verified close |",
        f"| Stop | {setup.stop} | {setup.lookback_sessions}d low "
        f"{setup.swing_low} less {STOP_ATR_BUFFER:g} x ATR |",
    ]
    for target in setup.targets:
        r = f"{target.r_multiple:g}R" if target.r_multiple else ""
        lines.append(f"| Target — {target.label} | {target.price} | {r} |")

    lines += [
        "",
        "### Risk",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Risk per unit | {setup.risk_per_unit} |",
        f"| Stop distance | {setup.stop_pct}% |",
        f"| ATR | {setup.atr} |",
    ]
    if setup.resistance_reward_risk:
        lines.append(f"| Reward:risk to lookback high | {setup.resistance_reward_risk}:1 |")

    lines += [
        "",
        f"### Size — {setup.risk_pct:.2%} of {setup.capital:,.0f} at risk",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Units | {setup.units} |",
        f"| Notional | {setup.notional} |",
        f"| Loss if stopped | {setup.max_loss} |",
    ]

    if setup.notes:
        lines += ["", "### Notes", ""]
        lines += [f"- {note}" for note in setup.notes]

    lines += [
        "",
        "Arithmetic on price history, not advice. The loss figure assumes the "
        "stop fills at its level; spot markets gap, and a stop does not "
        "guarantee a fill.",
    ]
    return "\n".join(lines)
