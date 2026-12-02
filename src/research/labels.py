"""Forward-return labels and simple rule-based baseline signals.

Timing convention (all prices are adjusted closes):

    signal date t      features are computed from data up to the close of t
    entry   t + lag    the position is opened at the close of day t + lag
    exit    t + lag + horizon

``lag=0`` reproduces the original pipeline (trade at the same close the
signal is computed on, which is optimistic). ``lag=1`` is the realistic
default: decide after the close of t, execute at the close of t + 1.

The label for a signal date t is only *known* after the close of
t + lag + horizon. The walk-forward engine uses that to purge training
rows whose labels overlap the test period.
"""

from __future__ import annotations

import pandas as pd


def add_forward_returns(
    panel: pd.DataFrame,
    horizon: int = 5,
    lag: int = 1,
) -> pd.DataFrame:
    """Add ``fwd_return`` (entry t+lag, exit t+lag+horizon) per ticker."""
    if horizon < 1 or lag < 0:
        raise ValueError("horizon must be >= 1 and lag >= 0")

    result = panel.sort_values(["ticker", "date"]).copy()
    prices = result.groupby("ticker")["adj_close"]

    entry = prices.shift(-lag)
    exit_ = prices.shift(-(lag + horizon))

    result["fwd_return"] = exit_ / entry - 1.0

    return result


def add_baseline_signals(panel: pd.DataFrame) -> pd.DataFrame:
    """Add classic cross-sectional signals used as baselines.

    All are computed from information available at the close of t.
    Higher value = more attractive.
    """
    result = panel.sort_values(["ticker", "date"]).copy()
    prices = result.groupby("ticker")["adj_close"]

    # 12-1 momentum: return from t-252 to t-21, skipping the last month
    # (Jegadeesh & Titman; avoids the short-term reversal effect).
    result["sig_momentum_12_1"] = prices.shift(21) / prices.shift(252) - 1.0

    # 1-month short-term reversal: last month's losers outperform.
    result["sig_reversal_1m"] = -result["return_20d"]

    # Low-volatility anomaly.
    result["sig_low_vol"] = -result["volatility_60d"]

    # High volatility: tests whether a model is just buying risk.
    result["sig_high_vol"] = result["volatility_60d"]

    # Relative strength vs SPY over 60 days.
    result["sig_rel_strength_60"] = result["relative_return_spy_60"]

    return result


BASELINE_SIGNALS = {
    "Momentum 12-1": "sig_momentum_12_1",
    "Reversal 1M": "sig_reversal_1m",
    "Low volatility": "sig_low_vol",
    "High volatility": "sig_high_vol",
    "Relative strength 60D": "sig_rel_strength_60",
}
