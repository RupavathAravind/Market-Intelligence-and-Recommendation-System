"""Portfolio construction, transaction costs and performance metrics.

Each rebalance period is one non-overlapping holding period of
``horizon`` trading days, so period returns can be compounded and
standard statistics (t-tests, Sharpe ratios) are not inflated by
overlapping observations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def periods_per_year(horizon: int) -> float:
    return 252.0 / horizon


# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------


def _weights(selected: pd.DataFrame, scheme: str) -> pd.Series:
    if scheme == "equal":
        w = pd.Series(1.0, index=selected["ticker"])
    elif scheme == "inverse_vol":
        # Risk-adjusted sizing: each holding contributes similar risk.
        vol = selected.set_index("ticker")["raw_volatility_60d"].clip(lower=1e-4)
        w = 1.0 / vol
    else:
        raise ValueError(f"Unknown weighting scheme: {scheme}")

    return w / w.sum()


def backtest_top_k(
    predictions: pd.DataFrame,
    score_column: str,
    top_k: int = 3,
    cost_bps: float = 5.0,
    weighting: str = "equal",
) -> pd.DataFrame:
    """Long-only top-k portfolio, rebalanced every period.

    Turnover is measured against the *drifted* previous weights (weights
    move with realised returns during the holding period), and costs are
    charged as ``cost_bps`` per unit of traded notional (sum of |dw|).
    """
    rows = []
    drifted: pd.Series = pd.Series(dtype=float)

    for date, group in predictions.groupby("date", sort=True):
        group = group.dropna(subset=[score_column, "fwd_return"])

        if len(group) < top_k:
            continue

        selected = group.nlargest(top_k, score_column)
        weights = _weights(selected, weighting)

        all_names = weights.index.union(drifted.index)
        turnover = (
            weights.reindex(all_names, fill_value=0.0)
            - drifted.reindex(all_names, fill_value=0.0)
        ).abs().sum()

        returns = selected.set_index("ticker")["fwd_return"]
        gross = float((weights * returns).sum())
        cost = turnover * cost_bps / 1e4

        grown = weights * (1.0 + returns)
        drifted = grown / grown.sum()

        rows.append(
            {
                "date": date,
                "gross_return": gross,
                "net_return": gross - cost,
                "turnover": turnover,
                "cost": cost,
                "holdings": ", ".join(selected["ticker"]),
            }
        )

    return pd.DataFrame(rows)


def long_short_spread(
    predictions: pd.DataFrame,
    score_column: str,
    k: int = 3,
) -> pd.Series:
    """Top-k minus bottom-k equal-weight forward return per period."""

    def spread(group):
        group = group.dropna(subset=[score_column, "fwd_return"])
        top = group.nlargest(k, score_column)["fwd_return"].mean()
        bottom = group.nsmallest(k, score_column)["fwd_return"].mean()
        return top - bottom

    return predictions.groupby("date").apply(spread, include_groups=False)


def benchmark_returns(predictions: pd.DataFrame, spy: pd.Series) -> pd.DataFrame:
    """Equal-weight universe and SPY returns aligned to rebalance dates."""
    universe = predictions.groupby("date")["fwd_return"].mean()
    return pd.DataFrame(
        {
            "universe": universe,
            "spy": spy.reindex(universe.index),
        }
    )


def random_top_k(
    predictions: pd.DataFrame,
    top_k: int = 3,
    simulations: int = 1000,
    seed: int = 7,
) -> np.ndarray:
    """Per-period returns of ``simulations`` random top-k portfolios.

    Returns an array of shape (simulations, periods). Used to place the
    model's Sharpe ratio inside the distribution of pure luck.
    """
    rng = np.random.default_rng(seed)
    groups = [
        g["fwd_return"].dropna().to_numpy()
        for _, g in predictions.groupby("date", sort=True)
    ]

    out = np.empty((simulations, len(groups)))

    for j, r in enumerate(groups):
        picks = np.argsort(rng.random((simulations, len(r))), axis=1)[:, :top_k]
        out[:, j] = r[picks].mean(axis=1)

    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def performance(returns: pd.Series, horizon: int = 5) -> dict:
    """Standard performance statistics for non-overlapping period returns."""
    r = returns.dropna()
    ppy = periods_per_year(horizon)

    curve = (1.0 + r).cumprod()
    drawdown = curve / curve.cummax() - 1.0
    years = len(r) / ppy

    downside = r[r < 0].std()

    return {
        "Annual return": curve.iloc[-1] ** (1 / years) - 1,
        "Annual volatility": r.std() * np.sqrt(ppy),
        "Sharpe": r.mean() / r.std() * np.sqrt(ppy),
        "Sortino": r.mean() / downside * np.sqrt(ppy) if downside > 0 else np.nan,
        "Max drawdown": drawdown.min(),
        "Hit rate": (r > 0).mean(),
        "Cumulative return": curve.iloc[-1] - 1,
        "Periods": len(r),
    }


def relative_stats(
    strategy: pd.Series,
    benchmark: pd.Series,
    horizon: int = 5,
) -> dict:
    """Active return vs a benchmark: mean, information ratio, t-stat."""
    active = (strategy - benchmark).dropna()
    ppy = periods_per_year(horizon)
    t = stats.ttest_1samp(active, 0.0)

    return {
        "Active return (ann.)": active.mean() * ppy,
        "Information ratio": active.mean() / active.std() * np.sqrt(ppy),
        "t-stat": t.statistic,
        "p-value": t.pvalue,
        "Active hit rate": (active > 0).mean(),
    }


def capm(strategy: pd.Series, market: pd.Series, horizon: int = 5) -> dict:
    """Regress period returns on SPY: beta, annualised alpha and its t-stat."""
    data = pd.concat([strategy, market], axis=1).dropna()
    y = data.iloc[:, 0].to_numpy()
    x = data.iloc[:, 1].to_numpy()

    result = stats.linregress(x, y)
    residual = y - (result.intercept + result.slope * x)
    n = len(y)
    se_alpha = np.sqrt(
        (residual @ residual) / (n - 2)
        * (1.0 / n + x.mean() ** 2 / ((x - x.mean()) ** 2).sum())
    )

    return {
        "Beta": result.slope,
        "Alpha (ann.)": result.intercept * periods_per_year(horizon),
        "Alpha t-stat": result.intercept / se_alpha,
    }


def information_coefficient(
    predictions: pd.DataFrame,
    score_column: str,
) -> pd.Series:
    """Per-date Spearman rank correlation between score and forward return."""

    def ic(group):
        group = group.dropna(subset=[score_column, "fwd_return"])
        if len(group) < 3:
            return np.nan
        return group[score_column].corr(group["fwd_return"], method="spearman")

    return predictions.groupby("date").apply(ic, include_groups=False).dropna()


def ic_summary(ic: pd.Series) -> dict:
    return {
        "Mean IC": ic.mean(),
        "IC std": ic.std(),
        "IC IR": ic.mean() / ic.std(),
        "IC t-stat": ic.mean() / ic.std() * np.sqrt(len(ic)),
        "IC > 0": (ic > 0).mean(),
    }


def signal_correlation(
    predictions: pd.DataFrame,
    a: str,
    b: str,
) -> float:
    """Average within-date Spearman correlation between two signals."""

    def corr(group):
        group = group.dropna(subset=[a, b])
        if len(group) < 3:
            return np.nan
        return group[a].corr(group[b], method="spearman")

    return predictions.groupby("date").apply(corr, include_groups=False).mean()
