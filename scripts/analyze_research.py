"""Step 2 of the research pipeline: turn saved predictions into reports.

Reads data/processed/research/<experiment>_predictions.pkl (produced by
scripts/run_walk_forward_research.py) and writes tables to
reports/<experiment>/.

Usage:
    python -m scripts.analyze_research production_replica
    python -m scripts.analyze_research production_replica clean_cs
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import BASE_DIR
from scripts.run_walk_forward_research import EXPERIMENTS, OUTPUT_DIR, load_panel
from src.research import backtest as bt
from src.research.labels import BASELINE_SIGNALS, add_forward_returns


REPORTS_DIR = BASE_DIR / "reports"
COST_BPS = 5.0


def _config(name):
    for config in EXPERIMENTS:
        if config.name == name:
            return config
    raise ValueError(f"Unknown experiment: {name}")


def _spy_context(panel, lag, horizon):
    """SPY forward returns plus regime indicators known at the signal date."""
    labelled = add_forward_returns(panel, horizon=horizon, lag=lag)
    spy = labelled[labelled["ticker"] == "SPY"].set_index("date").sort_index()

    vol = spy["volatility_20d"]
    return pd.DataFrame(
        {
            "spy_fwd": spy["fwd_return"],
            # Trend regime: SPY above its 200-day moving average.
            "bull": spy["price_vs_sma200"] > 0,
            # Volatility regime vs the *expanding* median (no look-ahead).
            "high_vol": vol > vol.expanding(252).median(),
        }
    )


def _print(title, frame, fmt="{:.3f}"):
    print(f"\n{title}\n" + "=" * len(title))
    print(frame.to_string(float_format=lambda x: fmt.format(x)))


def _within_between_ic(predictions, score_column, min_names=3):
    """Split ranking skill into within-sector and between-sector parts.

    within : per date, Spearman between each stock's score rank and return
             rank *inside its own sector* (sectors with < min_names stocks
             on that date are skipped) -> stock-picking skill.
    between: per date, Spearman across sectors between the sector's mean
             score and its mean return -> sector-timing skill.
    """
    df = predictions.dropna(subset=[score_column, "fwd_return", "sector"]).copy()
    size = df.groupby(["date", "sector"])["ticker"].transform("count")
    inside = df[size >= min_names].copy()
    grouped = inside.groupby(["date", "sector"])
    inside["s"] = grouped[score_column].rank(pct=True)
    inside["fwd_return"] = grouped["fwd_return"].rank(pct=True)
    within = bt.information_coefficient(inside, "s")

    sectors = (
        df.groupby(["date", "sector"])[[score_column, "fwd_return"]]
        .mean()
        .reset_index()
    )
    between = bt.information_coefficient(sectors, score_column)

    return within, between


def sector_analysis(predictions, holdings, out):
    rows = {}
    for label, column in [
        ("XGB score", "score"),
        ("High volatility (no ML)", "sig_high_vol"),
        ("Momentum 12-1 (no ML)", "sig_momentum_12_1"),
    ]:
        within, between = _within_between_ic(predictions, column)
        rows[label] = {
            "Within-sector IC": within.mean(),
            "Within t": within.mean() / within.std() * np.sqrt(len(within)),
            "Between-sector IC": between.mean(),
            "Between t": between.mean() / between.std() * np.sqrt(len(between)),
        }
    table = pd.DataFrame(rows).T
    table.to_csv(out / "sector_ic.csv")
    _print("Stock picking (within sector) vs sector timing (between sectors)", table)

    sector_of = predictions.drop_duplicates("ticker").set_index("ticker")["sector"]
    held = Counter(
        sector_of.get(t.strip()) for h_ in holdings["holdings"] for t in h_.split(",")
    )
    held = pd.Series(held, dtype=float)
    held = held / held.sum()
    universe_share = (
        predictions.groupby("sector")["ticker"].count()
        / predictions["ticker"].count()
    )
    exposure = pd.DataFrame(
        {"Share of holdings": held, "Share of universe": universe_share}
    ).fillna(0.0)
    exposure["Overweight"] = exposure["Share of holdings"] - exposure["Share of universe"]
    exposure = exposure.sort_values("Overweight", ascending=False)
    exposure.to_csv(out / "sector_exposure.csv")
    _print("Sector exposure of the model portfolio", exposure)


def analyze(name, panel):
    config = _config(name)
    predictions = pd.read_pickle(OUTPUT_DIR / f"{name}_predictions.pkl")
    contributions = pd.read_pickle(OUTPUT_DIR / f"{name}_contributions.pkl")
    out = REPORTS_DIR / name
    out.mkdir(parents=True, exist_ok=True)

    h = config.horizon
    k = config.top_k
    spy = _spy_context(panel, config.lag, h)
    bench = bt.benchmark_returns(predictions, spy["spy_fwd"])

    print(f"\n\n######## {name} ########")
    print(
        f"Universe: {len(config.universe)} assets | features: "
        f"{len(config.features)} | execution lag: {config.lag} day(s) | "
        f"cs-rank: {config.cross_sectional_rank}"
    )
    print(
        f"Test periods: {predictions['date'].nunique()} "
        f"({predictions['date'].min().date()} -> "
        f"{predictions['date'].max().date()}), top-{k}, "
        f"{COST_BPS:.0f} bps per unit traded"
    )

    # ------------------------------------------------------------------
    # Strategies
    # ------------------------------------------------------------------
    model_ew = bt.backtest_top_k(predictions, "score", k, COST_BPS, "equal")
    model_iv = bt.backtest_top_k(predictions, "score", k, COST_BPS, "inverse_vol")

    series = {
        "XGB top-k (net)": model_ew.set_index("date")["net_return"],
        "XGB top-k inv-vol (net)": model_iv.set_index("date")["net_return"],
    }
    turnover = {
        "XGB top-k (net)": model_ew["turnover"].mean(),
        "XGB top-k inv-vol (net)": model_iv["turnover"].mean(),
    }

    has_sectors = "sector" in predictions.columns and predictions["sector"].notna().any()
    if has_sectors:
        # Sector-neutral selection: rank stocks on their score relative to
        # the average score of their own sector on that date, so the
        # portfolio cannot win simply by loading up on one sector.
        predictions["score_sector_neutral"] = predictions["score"] - predictions.groupby(
            ["date", "sector"]
        )["score"].transform("mean")
        neutral = bt.backtest_top_k(
            predictions, "score_sector_neutral", k, COST_BPS, "equal"
        )
        series["XGB top-k sector-neutral (net)"] = neutral.set_index("date")["net_return"]
        turnover["XGB top-k sector-neutral (net)"] = neutral["turnover"].mean()

    for label, column in BASELINE_SIGNALS.items():
        result = bt.backtest_top_k(predictions, column, k, COST_BPS, "equal")
        series[f"{label} top-k (net)"] = result.set_index("date")["net_return"]
        turnover[f"{label} top-k (net)"] = result["turnover"].mean()

    series["Equal-weight universe"] = bench["universe"]
    series["SPY"] = bench["spy"]

    rows = []
    for label, returns in series.items():
        row = {"Strategy": label, **bt.performance(returns, h)}
        row["Avg turnover"] = turnover.get(label, np.nan)
        if label not in ("SPY",):
            row.update(bt.capm(returns, bench["spy"], h))
            vs = bt.relative_stats(returns, bench["universe"], h)
            row["Active vs EW (ann.)"] = vs["Active return (ann.)"]
            row["IR vs EW"] = vs["Information ratio"]
            row["t vs EW"] = vs["t-stat"]
        rows.append(row)

    perf = pd.DataFrame(rows).set_index("Strategy")
    perf.to_csv(out / "performance.csv")
    _print(
        "Performance (non-overlapping 5-day periods)",
        perf[
            [
                "Annual return",
                "Annual volatility",
                "Sharpe",
                "Max drawdown",
                "Hit rate",
                "Avg turnover",
                "Beta",
                "Alpha (ann.)",
                "Alpha t-stat",
                "Active vs EW (ann.)",
                "t vs EW",
            ]
        ],
    )

    # ------------------------------------------------------------------
    # Luck test: where does the model sit among random top-k portfolios?
    # ------------------------------------------------------------------
    rand = bt.random_top_k(predictions, k)
    ppy = bt.periods_per_year(h)
    rand_sharpe = rand.mean(axis=1) / rand.std(axis=1) * np.sqrt(ppy)
    rand_ann = rand.mean(axis=1) * ppy
    model_gross = model_ew.set_index("date")["gross_return"]
    model_sharpe = model_gross.mean() / model_gross.std() * np.sqrt(ppy)
    model_ann = model_gross.mean() * ppy
    luck = pd.DataFrame(
        {
            "Model (gross)": [model_ann, model_sharpe],
            "Random median": [np.median(rand_ann), np.median(rand_sharpe)],
            "Random 95th pct": [
                np.percentile(rand_ann, 95),
                np.percentile(rand_sharpe, 95),
            ],
            "Model percentile": [
                (rand_ann < model_ann).mean(),
                (rand_sharpe < model_sharpe).mean(),
            ],
        },
        index=["Mean return (ann., arithmetic)", "Sharpe"],
    )
    luck.to_csv(out / "random_portfolio_test.csv")
    _print(f"Model vs 1,000 random top-{k} portfolios", luck)

    # ------------------------------------------------------------------
    # Ranking quality: information coefficient
    # ------------------------------------------------------------------
    ic_rows = {}
    ic_model = bt.information_coefficient(predictions, "score")
    ic_rows["XGB score"] = bt.ic_summary(ic_model)
    for label, column in BASELINE_SIGNALS.items():
        ic_rows[label] = bt.ic_summary(bt.information_coefficient(predictions, column))

    # Skill net of volatility: correlate the score with the *risk-adjusted*
    # forward return (return / trailing 60-day volatility). A model that only
    # buys volatile assets scores ~0 here.
    risk_adjusted = predictions.assign(
        fwd_return=predictions["fwd_return"] / predictions["raw_volatility_60d"]
    )
    ic_rows["XGB score vs vol-adjusted return"] = bt.ic_summary(
        bt.information_coefficient(risk_adjusted, "score")
    )
    ic_table = pd.DataFrame(ic_rows).T
    ic_table.to_csv(out / "information_coefficient.csv")
    ic_model.rename("ic").to_csv(out / "ic_series.csv")
    _print("Rank IC (Spearman of score vs realised 5-day return)", ic_table)

    spread = bt.long_short_spread(predictions, "score", k)
    print(
        f"\nTop-{k} minus bottom-{k} spread: {spread.mean() * ppy:.2%} ann., "
        f"t = {spread.mean() / spread.std() * np.sqrt(len(spread)):.2f}"
    )

    # ------------------------------------------------------------------
    # What is the model actually doing? Exposure to simple signals.
    # ------------------------------------------------------------------
    exposure = pd.Series(
        {
            label: bt.signal_correlation(predictions, "score", column)
            for label, column in BASELINE_SIGNALS.items()
        },
        name="Avg cross-sectional Spearman with XGB score",
    )
    exposure.to_csv(out / "signal_exposure.csv")
    _print("Model score vs simple signals", exposure.to_frame())

    counts = Counter(
        t.strip() for h_ in model_ew["holdings"] for t in h_.split(",")
    )
    freq = (pd.Series(counts) / len(model_ew)).sort_values(ascending=False)
    freq.rename("share of periods held").to_csv(out / "selection_frequency.csv")
    print("\nSelection frequency: " + ", ".join(f"{k} {v:.0%}" for k, v in freq.items()))

    # ------------------------------------------------------------------
    # Transaction-cost sensitivity
    # ------------------------------------------------------------------
    cost_rows = {}
    for bps in [0, 5, 10, 20, 50]:
        r = bt.backtest_top_k(predictions, "score", k, bps, "equal")
        p = bt.performance(r.set_index("date")["net_return"], h)
        cost_rows[f"{bps} bps"] = {"Annual return": p["Annual return"], "Sharpe": p["Sharpe"]}
    costs = pd.DataFrame(cost_rows).T
    costs.to_csv(out / "cost_sensitivity.csv")
    _print(f"Cost sensitivity (XGB top-{k}, equal weight)", costs)

    # ------------------------------------------------------------------
    # Stability: by calendar year and by market regime
    # ------------------------------------------------------------------
    frame = pd.DataFrame(
        {
            "model": series["XGB top-k (net)"],
            "universe": bench["universe"],
            "spy": bench["spy"],
            "ic": ic_model,
        }
    ).join(spy[["bull", "high_vol"]])
    frame["active"] = frame["model"] - frame["universe"]
    frame["year"] = frame.index.year

    yearly = frame.groupby("year").agg(
        model=("model", lambda r: (1 + r).prod() - 1),
        universe=("universe", lambda r: (1 + r).prod() - 1),
        spy=("spy", lambda r: (1 + r).prod() - 1),
        mean_ic=("ic", "mean"),
        periods=("ic", "size"),
    )
    yearly["beat universe"] = yearly["model"] > yearly["universe"]
    yearly.to_csv(out / "yearly.csv")
    _print("By calendar year (compounded returns)", yearly)
    print(
        f"Years beating EW universe: {yearly['beat universe'].sum()} / {len(yearly)}"
    )

    regimes = []
    for column, labels in [("bull", ("SPY < 200d SMA", "SPY > 200d SMA")),
                           ("high_vol", ("Low vol", "High vol"))]:
        for value, label in zip([False, True], labels):
            subset = frame[frame[column] == value]
            regimes.append(
                {
                    "Regime": label,
                    "Periods": len(subset),
                    "Mean IC": subset["ic"].mean(),
                    "Active vs EW (ann.)": subset["active"].mean() * ppy,
                    "t (active)": subset["active"].mean()
                    / subset["active"].std()
                    * np.sqrt(len(subset)),
                }
            )
    regimes = pd.DataFrame(regimes).set_index("Regime")
    regimes.to_csv(out / "regimes.csv")
    _print("By market regime (known at signal date)", regimes)

    if has_sectors:
        sector_analysis(predictions, model_ew, out)

    # ------------------------------------------------------------------
    # Explainability: SHAP contributions across all OOS predictions
    # ------------------------------------------------------------------
    features = [c for c in contributions.columns if c not in ("date", "ticker")]
    shap = contributions[features].abs().mean().sort_values(ascending=False)
    shap.rename("mean |SHAP|").to_csv(out / "shap_importance.csv")
    _print("Top-10 features by mean |SHAP| (out-of-sample)", shap.head(10).to_frame(), "{:.4f}")

    # Save per-period backtest detail for charts.
    detail = pd.DataFrame(series)
    detail.index.name = "date"
    detail.to_csv(out / "period_returns.csv")

    return perf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--source", default="yfinance", choices=["yfinance", "db"])
    args = parser.parse_args()

    panels = {}
    for name in args.experiments:
        universe = _config(name).universe_name
        if universe not in panels:
            panels[universe] = load_panel(universe, args.source, "2010-01-01")
        analyze(name, panels[universe])


if __name__ == "__main__":
    main()
