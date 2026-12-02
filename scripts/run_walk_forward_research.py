"""Step 1 of the research pipeline: generate out-of-sample predictions.

Runs the purged walk-forward test for each experiment and saves the
predictions + SHAP contributions to data/processed/research/.
Step 2 (scripts/analyze_research.py) turns them into reports.

Usage:
    python -m scripts.run_walk_forward_research               # yfinance data
    python -m scripts.run_walk_forward_research --source db   # PostgreSQL
    python -m scripts.run_walk_forward_research --only clean_cs
"""

from __future__ import annotations

import argparse
import time

from config.assets import ASSETS
from config.universes import LARGE_CAP_100, sector_map
from config.settings import PROCESSED_DATA_DIR
from src.features.columns import CLEAN_FEATURE_COLUMNS, FEATURE_COLUMNS
from src.research.data import load_feature_panel
from src.research.labels import add_baseline_signals, add_forward_returns
from src.research.walk_forward import WalkForwardConfig, run_walk_forward


OUTPUT_DIR = PROCESSED_DATA_DIR / "research"

ALL_ASSETS = list(ASSETS)
ETFS = ["SPY", "GLD", "TLT"]
STOCKS = [t for t in ALL_ASSETS if t not in ETFS]
LARGE_CAP = list(LARGE_CAP_100)


EXPERIMENTS = [
    # Same features, universe and same-close execution as the original
    # walk_forward_backtest.py, but with trading-day purging and a much
    # longer test period.
    WalkForwardConfig(
        name="production_replica",
        features=FEATURE_COLUMNS,
        universe=ALL_ASSETS,
        lag=0,
    ),
    # Same model, realistic execution: trade at the next day's close.
    WalkForwardConfig(
        name="production_t1",
        features=FEATURE_COLUMNS,
        universe=ALL_ASSETS,
        lag=1,
    ),
    # Cleaned features (no price levels / duplicates), ranked
    # cross-sectionally within each date.
    WalkForwardConfig(
        name="clean_cs",
        features=CLEAN_FEATURE_COLUMNS,
        universe=ALL_ASSETS,
        lag=1,
        cross_sectional_rank=True,
    ),
    # As above, but a pure stock-selection problem (ETFs removed).
    WalkForwardConfig(
        name="clean_cs_stocks",
        features=CLEAN_FEATURE_COLUMNS,
        universe=STOCKS,
        lag=1,
        cross_sectional_rank=True,
    ),
    # Risk-adjusted target: rank by return / volatility during training,
    # to test whether any skill remains once "buy volatility" is not rewarded.
    WalkForwardConfig(
        name="clean_cs_voladj",
        features=CLEAN_FEATURE_COLUMNS,
        universe=ALL_ASSETS,
        lag=1,
        cross_sectional_rank=True,
        target="vol_adjusted",
    ),
    WalkForwardConfig(
        name="clean_cs_stocks_voladj",
        features=CLEAN_FEATURE_COLUMNS,
        universe=STOCKS,
        lag=1,
        cross_sectional_rank=True,
        target="vol_adjusted",
    ),
    # ~100 large-cap US stocks (approx. S&P 100). Relevance = return
    # deciles, top-10 portfolio, quarterly retraining (the training set is
    # ~8x larger than for 13 assets).
    WalkForwardConfig(
        name="lc100_clean_cs",
        features=CLEAN_FEATURE_COLUMNS,
        universe=LARGE_CAP,
        universe_name="largecap100",
        lag=1,
        cross_sectional_rank=True,
        relevance_bins=10,
        top_k=10,
        retrain_every=63,
    ),
    WalkForwardConfig(
        name="lc100_clean_cs_voladj",
        features=CLEAN_FEATURE_COLUMNS,
        universe=LARGE_CAP,
        universe_name="largecap100",
        lag=1,
        cross_sectional_rank=True,
        target="vol_adjusted",
        relevance_bins=10,
        top_k=10,
        retrain_every=63,
    ),
]


def load_panel(universe_name: str, source: str, start: str):
    """Feature panel + baseline signals (+ sector tags when available)."""
    panel = load_feature_panel(source=source, start=start, universe=universe_name)
    panel = add_baseline_signals(panel)
    sectors = sector_map(universe_name)
    if sectors:
        panel["sector"] = panel["ticker"].map(sectors)
    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="yfinance", choices=["yfinance", "db"])
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = {}

    for config in EXPERIMENTS:
        if args.only and config.name not in args.only:
            continue

        print(f"\n=== {config.name} ===")
        started = time.time()

        if config.universe_name not in panels:
            panels[config.universe_name] = load_panel(
                config.universe_name, args.source, args.start
            )
        panel = panels[config.universe_name]

        labelled = add_forward_returns(panel, horizon=config.horizon, lag=config.lag)
        predictions, contributions = run_walk_forward(labelled, config)

        predictions.to_pickle(OUTPUT_DIR / f"{config.name}_predictions.pkl")
        contributions.to_pickle(OUTPUT_DIR / f"{config.name}_contributions.pkl")

        print(
            f"Saved {len(predictions)} predictions over "
            f"{predictions['date'].nunique()} periods "
            f"({predictions['date'].min().date()} -> "
            f"{predictions['date'].max().date()}) "
            f"in {time.time() - started:.0f}s"
        )


if __name__ == "__main__":
    main()
