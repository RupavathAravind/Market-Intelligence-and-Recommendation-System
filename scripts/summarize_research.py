"""Collect the headline metrics of every analysed experiment into one table.

Writes reports/experiment_summary.csv and prints a Markdown table that can
be pasted into the README research log.

Usage:
    python -m scripts.summarize_research
"""

from __future__ import annotations

import pandas as pd

from config.settings import BASE_DIR
from scripts.run_walk_forward_research import EXPERIMENTS


REPORTS = BASE_DIR / "reports"


def build_summary() -> pd.DataFrame:
    """Headline metrics for every experiment that has been analysed."""
    rows = []
    for config in EXPERIMENTS:
        folder = REPORTS / config.name
        if not (folder / "performance.csv").exists():
            continue

        perf = pd.read_csv(folder / "performance.csv", index_col=0)
        ic = pd.read_csv(folder / "information_coefficient.csv", index_col=0)
        exposure = pd.read_csv(folder / "signal_exposure.csv", index_col=0).iloc[:, 0]
        luck = pd.read_csv(folder / "random_portfolio_test.csv", index_col=0)
        yearly = pd.read_csv(folder / "yearly.csv")
        model = perf.loc["XGB top-k (net)"]

        rows.append(
            {
                "Experiment": config.name,
                "Universe": len(config.universe),
                "Features": len(config.features),
                "Fill": f"t+{config.lag}",
                "Target": config.target,
                "Annual return": model["Annual return"],
                "Sharpe": model["Sharpe"],
                "Max DD": model["Max drawdown"],
                "Beta": model["Beta"],
                "Alpha t": model["Alpha t-stat"],
                "Mean IC": ic.loc["XGB score", "Mean IC"],
                "IC t": ic.loc["XGB score", "IC t-stat"],
                "Vol-adj IC": ic.loc["XGB score vs vol-adjusted return", "Mean IC"],
                "Vol-adj IC t": ic.loc["XGB score vs vol-adjusted return", "IC t-stat"],
                "Corr. w/ high-vol": exposure["High volatility"],
                "Sharpe pct vs random": luck.loc["Sharpe", "Model percentile"],
                "Years > EW": f"{int(yearly['beat universe'].sum())}/{len(yearly)}",
                "EW universe Sharpe": perf.loc["Equal-weight universe", "Sharpe"],
                "High-vol rule Sharpe": perf.loc["High volatility top-k (net)", "Sharpe"],
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).set_index("Experiment")


def main():
    summary = build_summary()
    summary.to_csv(REPORTS / "experiment_summary.csv")

    pct = ["Annual return", "Max DD", "Sharpe pct vs random"]
    shown = summary.copy()
    for column in shown.columns:
        if column in pct:
            shown[column] = shown[column].map(lambda v: f"{v:.0%}")
        elif column in ("Mean IC", "Vol-adj IC"):
            shown[column] = shown[column].map(lambda v: f"{v:.3f}")
        elif shown[column].dtype.kind == "f":
            shown[column] = shown[column].map(lambda v: f"{v:.2f}")
    print(shown.to_markdown())


if __name__ == "__main__":
    main()
