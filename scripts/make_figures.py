"""Step 3 of the research pipeline: figures for the README / results report.

Reads the CSVs written by scripts/analyze_research.py and saves PNGs to
reports/figures/.

Usage:
    python -m scripts.make_figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config.settings import BASE_DIR  # noqa: E402
from scripts.run_walk_forward_research import EXPERIMENTS  # noqa: E402


REPORTS = BASE_DIR / "reports"
FIGURES = REPORTS / "figures"

# Validated categorical palette (fixed order) and chart chrome.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MUTED = "#9c9c9c"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

EXPERIMENT_LABELS = {
    "production_replica": "Original model\n(same-close fill)",
    "production_t1": "Original model\n(next-day fill)",
    "clean_cs": "Clean features,\ncross-sectional ranks",
    "clean_cs_stocks": "Clean features,\nstocks only",
    "clean_cs_voladj": "Clean features,\nvol-adjusted target",
    "clean_cs_stocks_voladj": "Clean features, stocks,\nvol-adjusted target",
    "lc100_clean_cs": "100 large caps,\nclean features",
    "lc100_clean_cs_voladj": "100 large caps,\nvol-adjusted target",
}

TOP_K = {config.name: config.top_k for config in EXPERIMENTS}

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.75,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _title(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9.5)


def equity_curves(experiment: str, title: str):
    """Growth of $1: model vs the no-ML high-volatility rule vs benchmarks."""
    data = pd.read_csv(REPORTS / experiment / "period_returns.csv", parse_dates=["date"])
    data = data.set_index("date")

    lines = [
        ("XGB top-k (net)", f"XGBoost top-{TOP_K[experiment]}", SERIES[0]),
        ("High volatility top-k (net)", f"{TOP_K[experiment]} most volatile (no ML)", SERIES[1]),
        ("Equal-weight universe", "Equal-weight universe", SERIES[2]),
        ("SPY", "SPY", SERIES[3]),
    ]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ends = []
    for column, label, color in lines:
        curve = (1 + data[column].fillna(0)).cumprod()
        ax.plot(curve.index, curve.values, color=color, lw=1.6, label=label)
        ends.append((curve.iloc[-1], label, color))

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_ylabel("Growth of $1 (log scale)")

    # Direct labels at line ends, nudged apart to avoid collisions.
    ends.sort()
    last_y = 0
    for value, label, color in ends:
        y = max(value, last_y * 1.22) if last_y else value
        ax.annotate(
            f"{label}  ${value:,.0f}",
            xy=(data.index[-1], y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
        last_y = y

    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.margins(x=0)
    _title(
        ax,
        title,
        "Walk-forward out-of-sample, 2015-2026, weekly rebalance, 5 bps costs. "
        f"Model: {EXPERIMENT_LABELS[experiment].replace(chr(10), ' ')}",
    )
    fig.savefig(FIGURES / f"equity_curves_{experiment}.png")
    plt.close(fig)


# Per-label (dx, dy, horizontal alignment) to keep scatter labels apart.
LABEL_OFFSETS = {
    "Relative strength": (-8, 10, "right"),
    "Momentum 12-1": (-8, -12, "right"),
    "High volatility": (-8, 0, "right"),
    "XGBoost": (8, 6, "left"),
}


LABEL_OFFSETS_LC100 = {
    "XGBoost": (8, 8, "left"),
    "XGBoost, vol-adjusted target": (-8, 10, "right"),
    "High volatility": (-8, -12, "right"),
    "Relative strength": (-8, 0, "right"),
    "Low volatility": (-8, 0, "right"),
    "SPY": (8, -8, "left"),
    "Equal-weight universe": (8, 6, "left"),
}


def risk_return(
    experiment: str,
    title: str,
    offsets: dict | None = None,
    model_variants: bool = True,
    extra_model: tuple[str, str] | None = None,
):
    """Annual return vs volatility: higher return is bought with higher risk.

    extra_model: (experiment, label) of another experiment whose XGBoost
    portfolio is added as an extra point.
    """
    offsets = LABEL_OFFSETS if offsets is None else offsets
    perf = pd.read_csv(REPORTS / experiment / "performance.csv", index_col=0)
    if extra_model is not None:
        other = pd.read_csv(REPORTS / extra_model[0] / "performance.csv", index_col=0)
        perf.loc["XGB extra"] = other.loc["XGB top-k (net)"]
    names = {
        "XGB top-k (net)": "XGBoost",
        **(
            {
                "XGB top-k inv-vol (net)": "XGBoost, inverse-vol",
                "XGB top-k sector-neutral (net)": "XGBoost, sector-neutral",
            }
            if model_variants
            else {}
        ),
        **({"XGB extra": extra_model[1]} if extra_model else {}),
        "Momentum 12-1 top-k (net)": "Momentum 12-1",
        "Reversal 1M top-k (net)": "Reversal 1M",
        "Low volatility top-k (net)": "Low volatility",
        "High volatility top-k (net)": "High volatility",
        "Relative strength 60D top-k (net)": "Relative strength",
        "Equal-weight universe": "Equal-weight universe",
        "SPY": "SPY",
    }
    fig, ax = plt.subplots(figsize=(7.5, 5))

    for key, label in names.items():
        if key not in perf.index:
            continue
        x = perf.loc[key, "Annual volatility"]
        y = perf.loc[key, "Annual return"]
        is_model = key.startswith("XGB")
        ax.scatter(
            x, y, s=70 if is_model else 45,
            color=SERIES[0] if is_model else MUTED,
            edgecolor="white", linewidth=1.5, zorder=3,
        )
        dx, dy, ha = offsets.get(label, (7, 0, "left"))
        ax.annotate(
            f"{label}\nSharpe {perf.loc[key, 'Sharpe']:.2f}",
            (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, color=INK if is_model else INK_2, va="center", ha=ha,
        )

    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised return (net of costs)")
    ax.set_xlim(0, perf["Annual volatility"].max() * 1.12)
    ax.set_ylim(0, perf["Annual return"].max() * 1.12)
    _title(
        ax,
        title,
        f"Each point is a top-{TOP_K[experiment]} strategy or benchmark, 2015-2026",
    )
    fig.savefig(FIGURES / f"risk_return_{experiment}.png")
    plt.close(fig)


def ic_comparison(experiments: list[str], baseline_from: str, filename: str, subtitle: str):
    """Mean rank IC (with 95% interval) for each model variant and baselines."""
    rows = []
    for exp in experiments:
        ic = pd.read_csv(REPORTS / exp / "information_coefficient.csv", index_col=0)
        n = pd.read_csv(REPORTS / exp / "ic_series.csv").shape[0]
        rows.append((EXPERIMENT_LABELS[exp].replace("\n", " "), ic.loc["XGB score"], n, True))

    base = pd.read_csv(REPORTS / baseline_from / "information_coefficient.csv", index_col=0)
    n = pd.read_csv(REPORTS / baseline_from / "ic_series.csv").shape[0]
    for name in base.index.drop(["XGB score", "XGB score vs vol-adjusted return"], errors="ignore"):
        rows.append((f"{name} (no ML)", base.loc[name], n, False))

    rows.sort(key=lambda r: r[1]["Mean IC"])
    fig, ax = plt.subplots(figsize=(8, 0.48 * len(rows) + 1.3))

    for i, (label, stats, n, is_model) in enumerate(rows):
        mean = stats["Mean IC"]
        half = 1.96 * stats["IC std"] / np.sqrt(n)
        color = SERIES[0] if is_model else MUTED
        ax.barh(i, mean, height=0.55, color=color, zorder=2)
        ax.errorbar(mean, i, xerr=half, color=INK_2, capsize=3, lw=1, zorder=3)
        ax.text(
            max(mean + half, 0) + 0.003, i,
            f"{mean:+.3f}  (t = {stats['IC t-stat']:.1f})",
            va="center", fontsize=8.5, color=INK,
        )

    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.axvline(0, color=AXIS, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean rank IC: Spearman(score, next 5-day return), with 95% interval")
    _title(
        ax,
        "Ranking skill is small and similar to simple factors",
        subtitle,
    )
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def rolling_ic(experiments: list[str], filename: str = "rolling_ic.png", window: int = 52):
    fig, ax = plt.subplots(figsize=(9, 4))
    for color, exp in zip(SERIES, experiments):
        ic = pd.read_csv(REPORTS / exp / "ic_series.csv", parse_dates=["date"]).set_index("date")["ic"]
        roll = ic.rolling(window).mean()
        ax.plot(roll.index, roll.values, color=color, lw=1.6,
                label=EXPERIMENT_LABELS[exp].replace("\n", " "))
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_ylabel(f"Rolling {window}-week mean rank IC")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.margins(x=0)
    _title(ax, "Ranking skill is unstable over time",
           "One-year rolling average of weekly out-of-sample rank IC")
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def shap_importance(experiments: list[str], filename: str = "shap_importance.png", top: int = 10):
    fig, axes = plt.subplots(1, len(experiments), figsize=(5.2 * len(experiments), 4.2))
    axes = np.atleast_1d(axes)
    for ax, exp in zip(axes, experiments):
        shap = pd.read_csv(REPORTS / exp / "shap_importance.csv", index_col=0).iloc[:, 0]
        shap = shap.head(top)[::-1]
        ax.barh(shap.index, shap.values, color=SERIES[0], height=0.6, zorder=2)
        ax.grid(axis="y", visible=False)
        ax.set_title(EXPERIMENT_LABELS[exp].replace("\n", " "), loc="left", fontsize=10.5)
        ax.set_xlabel("Mean |SHAP contribution|")
        ax.tick_params(axis="y", labelsize=9)
    fig.suptitle(
        "What drives the score: out-of-sample SHAP importance",
        x=0.01, ha="left", fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    done = {e for e in EXPERIMENT_LABELS if (REPORTS / e / "performance.csv").exists()}

    # Phase 1: 13 hand-picked assets.
    phase1 = [e for e in EXPERIMENT_LABELS if e in done and not e.startswith("lc100")]
    if "production_t1" in done:
        equity_curves("production_t1", "The model tracks a simple 'buy the most volatile' rule")
        risk_return("production_t1", "Higher returns come with proportionally higher risk")
    if len(phase1) >= 2:
        ic_comparison(
            phase1, "production_t1", "ic_comparison.png",
            "Blue = XGBoost variants, grey = rule-based baselines (13-asset universe)",
        )
        rolling_ic([e for e in ("production_t1", "clean_cs") if e in done])
        shap_importance([e for e in ("production_t1", "clean_cs") if e in done])

    # Phase 2: ~100 large-cap stocks.
    phase2 = [e for e in EXPERIMENT_LABELS if e in done and e.startswith("lc100")]
    if "lc100_clean_cs" in done:
        equity_curves("lc100_clean_cs", PHASE2_TITLES["equity"])
        risk_return(
            "lc100_clean_cs",
            PHASE2_TITLES["risk_return"],
            offsets=LABEL_OFFSETS_LC100,
            model_variants=False,
            extra_model=(
                ("lc100_clean_cs_voladj", "XGBoost, vol-adjusted target")
                if "lc100_clean_cs_voladj" in done
                else None
            ),
        )
        ic_comparison(
            phase2, "lc100_clean_cs", "ic_comparison_lc100.png",
            "Blue = XGBoost variants, grey = rule-based baselines (~100 large caps)",
        )
        rolling_ic(phase2, "rolling_ic_lc100.png")
        shap_importance(phase2, "shap_importance_lc100.png")

    print(f"Saved figures to {FIGURES}")


# Chart titles state the finding; set after reading the phase-2 results.
PHASE2_TITLES = {
    "equity": "At 100 stocks the model still tracks the volatility rule",
    "risk_return": "Both model variants sit on the same risk-return line as simple rules",
}


if __name__ == "__main__":
    main()
