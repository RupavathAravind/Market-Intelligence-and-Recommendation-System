import pandas as pd

from src.database.market_data import load_market_data
from src.features.feature_engine import build_features


def main():
    print("Loading market data from PostgreSQL...")

    market_data = load_market_data()

    print(f"Market data shape: {market_data.shape}")
    print()

    print("Building all market features...")

    features = build_features(market_data)

    print(f"Feature dataset shape: {features.shape}")
    print()

    print("Feature columns:")
    for column in features.columns:
        print(f"  - {column}")

    print()
    print("First 5 rows:")
    print(features.head())

    print()
    print("Last 5 rows:")
    print(features.tail())

    print()
    print("Missing values:")
    print(features.isna().sum())

    print()
    print("Unique tickers:")
    print(features["ticker"].unique())

    print()
    print("Rows per ticker:")
    print(features.groupby("ticker").size())


if __name__ == "__main__":
    main()