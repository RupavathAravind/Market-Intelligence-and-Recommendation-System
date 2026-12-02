"""'Backtest & Research' dashboard view.

Reads the files written by the research pipeline:

    scripts/run_walk_forward_research.py  -> data/processed/research/*.pkl
    scripts/analyze_research.py           -> reports/<experiment>/*.csv

Experiments are discovered from the runner's EXPERIMENTS list, so a newly
computed experiment appears here automatically once it has been analysed.
Files are cached by modification time, so refreshed results show up on the
next page load. No API or database is required.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from config.settings import BASE_DIR


REPORTS = BASE_DIR / "reports"
PREDICTIONS = BASE_DIR / "data" / "processed" / "research"
README = BASE_DIR / "README.md"

# Fixed colour per strategy (identity never depends on rank or filter).
STRATEGY_COLORS = {
    "XGB top-k (net)": "#257de0",
    "High volatility top-k (net)": "#f47230",
    "Equal-weight universe": "#00b894",
    "SPY": "#f2a600",
    "Momentum 12-1 top-k (net)": "#ee7fac",
    "Relative strength 60D top-k (net)": "#008a17",
    "XGB top-k sector-neutral (net)": "#6a4ce2",
    "XGB top-k inv-vol (net)": "#ec4647",
    "Low volatility top-k (net)": "#9c9c9c",
    "Reversal 1M top-k (net)": "#666666",
}
DEFAULT_STRATEGIES = [
    "XGB top-k (net)",
    "High volatility top-k (net)",
    "Equal-weight universe",
    "SPY",
]
PERCENT_COLUMNS = {
    "Annual return",
    "Annual volatility",
    "Max drawdown",
    "Hit rate",
    "Cumulative return",
    "Alpha (ann.)",
    "Active vs EW (ann.)",
    "Active return (ann.)",
    "Share of holdings",
    "Share of universe",
    "Overweight",
    "model",
    "universe",
    "spy",
}


# ---------------------------------------------------------------------------
# Experiment discovery and file loading
# ---------------------------------------------------------------------------


def experiment_configs():
    from scripts.run_walk_forward_research import EXPERIMENTS

    return EXPERIMENTS


def phase_of(config) -> str:
    if config.universe_name == "largecap100":
        return "Phase 2 – ~100 large caps"
    return "Phase 1 – 13 assets"


def describe(config) -> str:
    return (
        f"{len(config.universe)} assets · {len(config.features)} features · "
        f"fill t+{config.lag} · target: {config.target} · top-{config.top_k}"
    )


def status_of(name: str) -> str:
    if (REPORTS / name / "performance.csv").exists():
        return "✅ Analysed"
    if (PREDICTIONS / f"{name}_predictions.pkl").exists():
        return "⏳ Predictions saved – not yet analysed"
    return "⬜ Not run yet"


def next_command(name: str) -> str:
    status = status_of(name)
    if status.startswith("✅"):
        return ""
    if status.startswith("⏳"):
        return f"python -m scripts.analyze_research {name}"
    return (
        f"python -m scripts.run_walk_forward_research --only {name} && "
        f"python -m scripts.analyze_research {name}"
    )


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_csv_cached(path: str, mtime: float, index_col) -> pd.DataFrame:
    return pd.read_csv(path, index_col=index_col)


def read_report(name: str, filename: str, index_col=0) -> pd.DataFrame | None:
    path = REPORTS / name / filename
    if not path.exists():
        return None
    return _read_csv_cached(str(path), _mtime(path), index_col)


@st.cache_data(show_spinner=False)
def _summary_cached(signature: tuple) -> pd.DataFrame:
    from scripts.summarize_research import build_summary

    return build_summary()


def load_summary() -> pd.DataFrame:
    signature = tuple(
        _mtime(REPORTS / c.name / "performance.csv") for c in experiment_configs()
    )
    return _summary_cached(signature)


def research_log_markdown() -> str:
    """The 'What we learned' section of README.md (single source of truth)."""
    if not README.exists():
        return "README.md not found."
    text = README.read_text(encoding="utf-8")
    start = text.find("## What we learned")
    if start == -1:
        return "No research log found in README.md."
    end = text.find("\n## ", start + 5)
    return text[start:end if end != -1 else None]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def formatted(frame: pd.DataFrame, decimals: int = 3) -> pd.io.formats.style.Styler:
    formats = {}
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        formats[column] = "{:.1%}" if column in PERCENT_COLUMNS else f"{{:.{decimals}f}}"
    return frame.style.format(formats, na_rep="–")


def bar_chart(series: pd.Series, title: str, value_title: str, percent=False):
    data = series.rename("value").rename_axis("label").reset_index()
    axis_format = "%" if percent else ".3f"
    return (
        alt.Chart(data, title=title)
        .mark_bar(color="#257de0", cornerRadiusEnd=3)
        .encode(
            x=alt.X("value:Q", title=value_title, axis=alt.Axis(format=axis_format)),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("label:N", title=""),
                alt.Tooltip("value:Q", title=value_title, format=axis_format),
            ],
        )
        .properties(height=max(160, 22 * len(data)))
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def status_and_summary() -> None:
    st.subheader("Experiments")
    rows = [
        {
            "Phase": phase_of(c),
            "Experiment": c.name,
            "Status": status_of(c.name),
            "Setup": describe(c),
            "Command to compute": next_command(c.name),
        }
        for c in experiment_configs()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Experiments marked ⏳ or ⬜ appear in the detail view as soon as their "
        "reports exist. Use 'Refresh dashboard data' in the sidebar to reload."
    )

    summary = load_summary()
    if summary.empty:
        st.info("No experiments have been analysed yet.")
        return

    st.subheader("Headline comparison")
    st.caption(
        "Out-of-sample 2015–2026, weekly rebalance, next-day execution unless "
        "stated, 5 bps per unit traded. 'Vol-adj IC' = rank IC against "
        "return ÷ volatility: skill that is not just a volatility bet."
    )
    st.dataframe(summary, width="stretch")


def performance_tab(name: str, k: int) -> None:
    perf = read_report(name, "performance.csv")
    ic = read_report(name, "information_coefficient.csv")
    returns = read_report(name, "period_returns.csv", index_col="date")

    model = perf.loc["XGB top-k (net)"]
    universe = perf.loc["Equal-weight universe"]
    cols = st.columns(6)
    cols[0].metric(
        "Annual return (net)",
        f"{model['Annual return']:.1%}",
        f"{model['Annual return'] - universe['Annual return']:+.1%} vs EW universe",
    )
    cols[1].metric(
        "Sharpe",
        f"{model['Sharpe']:.2f}",
        f"{model['Sharpe'] - universe['Sharpe']:+.2f} vs EW universe",
    )
    cols[2].metric("Max drawdown", f"{model['Max drawdown']:.1%}")
    cols[3].metric("Beta to SPY", f"{model['Beta']:.2f}")
    cols[4].metric(
        "Rank IC",
        f"{ic.loc['XGB score', 'Mean IC']:.3f}",
        f"t = {ic.loc['XGB score', 'IC t-stat']:.1f}",
        delta_color="off",
    )
    if "XGB score vs vol-adjusted return" in ic.index:
        cols[5].metric(
            "Vol-adjusted IC",
            f"{ic.loc['XGB score vs vol-adjusted return', 'Mean IC']:.3f}",
            f"t = {ic.loc['XGB score vs vol-adjusted return', 'IC t-stat']:.1f}",
            delta_color="off",
        )

    st.subheader(f"Growth of $1 (top-{k} portfolios vs benchmarks)")
    available = list(returns.columns)
    chosen = st.multiselect(
        "Strategies",
        available,
        default=[s for s in DEFAULT_STRATEGIES if s in available],
        key=f"strategies_{name}",
    )
    if chosen:
        curves = (1 + returns[chosen].fillna(0)).cumprod()
        curves.index = pd.to_datetime(curves.index)
        data = curves.rename_axis("date").reset_index().melt(
            "date", var_name="Strategy", value_name="Growth of $1"
        )
        domain = [s for s in STRATEGY_COLORS if s in chosen] + [
            s for s in chosen if s not in STRATEGY_COLORS
        ]
        palette = [STRATEGY_COLORS.get(s, "#9c9c9c") for s in domain]
        chart = (
            alt.Chart(data)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("Growth of $1:Q", scale=alt.Scale(type="log"), title="Growth of $1 (log)"),
                color=alt.Color("Strategy:N", scale=alt.Scale(domain=domain, range=palette)),
                tooltip=["date:T", "Strategy:N", alt.Tooltip("Growth of $1:Q", format="$.2f")],
            )
            .properties(height=380)
            .interactive(bind_y=False)
        )
        st.altair_chart(chart, width="stretch")

    st.subheader("All strategies")
    columns = [
        c
        for c in [
            "Annual return", "Annual volatility", "Sharpe", "Max drawdown",
            "Hit rate", "Avg turnover", "Beta", "Alpha (ann.)", "Alpha t-stat",
            "Active vs EW (ann.)", "t vs EW",
        ]
        if c in perf.columns
    ]
    st.dataframe(formatted(perf[columns], 2), width="stretch")

    luck = read_report(name, "random_portfolio_test.csv")
    if luck is not None:
        st.caption(
            f"Luck test: the model's Sharpe ratio beats "
            f"{luck.loc['Sharpe', 'Model percentile']:.0%} of 1,000 random "
            f"top-{k} portfolios drawn from the same universe."
        )


def ranking_tab(name: str) -> None:
    ic = read_report(name, "information_coefficient.csv")
    st.subheader("Rank IC: Spearman(score, next 5-day return)")
    st.dataframe(formatted(ic, 3), width="stretch")

    series = read_report(name, "ic_series.csv", index_col="date")
    if series is not None:
        window = st.slider("Rolling window (weeks)", 13, 104, 52, key=f"ic_window_{name}")
        rolling = series["ic"].rolling(window).mean().dropna()
        rolling.index = pd.to_datetime(rolling.index)
        data = rolling.rename("Rolling IC").rename_axis("date").reset_index()
        line = alt.Chart(data).mark_line(color="#257de0", strokeWidth=2).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("Rolling IC:Q", title=f"{window}-week mean rank IC"),
            tooltip=["date:T", alt.Tooltip("Rolling IC:Q", format=".3f")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#c2c2c2").encode(y="y:Q")
        st.altair_chart((zero + line).properties(height=300), width="stretch")


def stability_tab(name: str) -> None:
    yearly = read_report(name, "yearly.csv", index_col="year")
    if yearly is not None:
        st.subheader("By calendar year")
        beat = int(yearly["beat universe"].sum())
        st.caption(f"The model beat the equal-weight universe in {beat} of {len(yearly)} years.")
        st.dataframe(formatted(yearly, 3), width="stretch")

    regimes = read_report(name, "regimes.csv")
    if regimes is not None:
        st.subheader("By market regime (known at the signal date)")
        st.dataframe(formatted(regimes, 3), width="stretch")

    costs = read_report(name, "cost_sensitivity.csv")
    if costs is not None:
        st.subheader("Transaction-cost sensitivity")
        st.dataframe(formatted(costs, 2), width="stretch")


def drivers_tab(name: str) -> None:
    exposure = read_report(name, "signal_exposure.csv")
    if exposure is not None:
        st.altair_chart(
            bar_chart(
                exposure.iloc[:, 0],
                "How closely the model's ranking follows simple signals",
                "Avg cross-sectional Spearman with model score",
            ),
            width="stretch",
        )

    left, right = st.columns(2)
    shap = read_report(name, "shap_importance.csv")
    if shap is not None:
        left.altair_chart(
            bar_chart(shap.iloc[:15, 0], "Top features (out-of-sample SHAP)", "Mean |SHAP|"),
            width="stretch",
        )
    frequency = read_report(name, "selection_frequency.csv")
    if frequency is not None:
        right.altair_chart(
            bar_chart(
                frequency.iloc[:15, 0],
                "Most frequently held",
                "Share of periods held",
                percent=True,
            ),
            width="stretch",
        )


def sectors_tab(name: str) -> None:
    sector_ic = read_report(name, "sector_ic.csv")
    exposure = read_report(name, "sector_exposure.csv")
    if sector_ic is None:
        st.info("Sector analysis is only available for the phase-2 (large-cap) universe.")
        return

    st.subheader("Stock picking vs sector timing")
    st.caption(
        "Within-sector IC: does the score rank stocks correctly *inside* each "
        "sector? Between-sector IC: does it pick the right sectors?"
    )
    st.dataframe(formatted(sector_ic, 3), width="stretch")

    if exposure is not None:
        st.altair_chart(
            bar_chart(
                exposure["Overweight"],
                "Sector over/underweight of the model portfolio vs the universe",
                "Overweight",
                percent=True,
            ),
            width="stretch",
        )


def experiment_detail() -> None:
    analysed = [c for c in experiment_configs() if status_of(c.name).startswith("✅")]
    if not analysed:
        st.info("No experiments have been analysed yet.")
        return

    labels = {f"{phase_of(c)} · {c.name}": c for c in analysed}
    choice = st.selectbox("Experiment", list(labels), key="research_experiment")
    config = labels[choice]
    st.caption(describe(config))

    tabs = st.tabs(["Performance", "Ranking quality", "Stability", "What drives it", "Sectors"])
    with tabs[0]:
        performance_tab(config.name, config.top_k)
    with tabs[1]:
        ranking_tab(config.name)
    with tabs[2]:
        stability_tab(config.name)
    with tabs[3]:
        drivers_tab(config.name)
    with tabs[4]:
        sectors_tab(config.name)


def research_section() -> None:
    st.header("Backtest & Research")
    st.caption(
        "Purged walk-forward evaluation, 2015–2026 out-of-sample. Results are "
        "read from reports/ – no API or database needed."
    )

    overview, detail, log = st.tabs(
        ["Experiments & summary", "Experiment detail", "Research log"]
    )
    with overview:
        status_and_summary()
    with detail:
        experiment_detail()
    with log:
        st.markdown(research_log_markdown())
