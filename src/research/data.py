"""Data access for the research harness.

Two sources produce the same long-format price panel
(ticker, date, open, high, low, close, adj_close, volume):

* ``"db"``       - the project's PostgreSQL ``market_data`` table.
* ``"yfinance"`` - a direct download, so experiments can be reproduced
                   without a database (and over a longer history than the
                   5-year default used by the ingestion pipeline).

Features are then built with the production ``build_features`` function,
so research and production use identical feature definitions.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR
from config.universes import tickers_for
from src.features.feature_engine import build_features


PRICE_COLUMNS = [
    "ticker",
    "date",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]


def download_prices(
    tickers: list[str] | None = None,
    start: str = "2010-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV + adjusted close for all tickers from Yahoo."""
    import yfinance as yf

    tickers = tickers or tickers_for("core13")

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="column",
    )

    if raw.empty:
        raise ValueError("No price data returned by yfinance.")

    long = (
        raw.stack(level=1, future_stack=True)
        .rename_axis(["date", "ticker"])
        .reset_index()
        .rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
    )

    long = long.dropna(subset=["adj_close", "close"])
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None)

    return (
        long[PRICE_COLUMNS]
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )


def load_prices_from_db() -> pd.DataFrame:
    """Load the price panel from PostgreSQL (requires a configured .env)."""
    from src.database.market_data import load_market_data

    prices = load_market_data()
    prices["date"] = pd.to_datetime(prices["date"])

    for column in ["open", "high", "low", "close", "adj_close", "volume"]:
        prices[column] = pd.to_numeric(prices[column], errors="coerce")

    return prices[PRICE_COLUMNS]


def _suffix(universe: str) -> str:
    # Keep the original cache names for the default universe.
    return "" if universe == "core13" else f"_{universe}"


def load_prices(
    source: str = "yfinance",
    start: str = "2010-01-01",
    end: str | None = None,
    refresh: bool = False,
    universe: str = "core13",
) -> pd.DataFrame:
    """Return the price panel, caching yfinance downloads under data/raw."""
    if source == "db":
        return load_prices_from_db()

    if source != "yfinance":
        raise ValueError(f"Unknown source: {source}")

    cache = RAW_DATA_DIR / f"research_prices_{start}_{end or 'latest'}{_suffix(universe)}.csv"

    if cache.exists() and not refresh:
        return pd.read_csv(cache, parse_dates=["date"])

    prices = download_prices(tickers=tickers_for(universe), start=start, end=end)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache, index=False)

    return prices


def load_feature_panel(
    source: str = "yfinance",
    start: str = "2010-01-01",
    end: str | None = None,
    refresh: bool = False,
    universe: str = "core13",
) -> pd.DataFrame:
    """Return prices merged with all engineered features (cached)."""
    cache = (
        PROCESSED_DATA_DIR
        / f"research_features_{source}_{start}_{end or 'latest'}{_suffix(universe)}.pkl"
    )

    if cache.exists() and not refresh:
        return pd.read_pickle(cache)

    prices = load_prices(source=source, start=start, end=end, refresh=refresh, universe=universe)
    features = build_features(prices)

    panel = prices.merge(
        features,
        on=["ticker", "date"],
        how="left",
        validate="one_to_one",
    )

    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    panel.to_pickle(cache)

    return panel
