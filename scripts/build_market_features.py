from src.database.market_data import load_market_data
from src.database.market_features import (
    create_market_features_table,
    upsert_market_features,
    verify_market_features,
)
from src.features.feature_engine import build_features


def main():
    print("Loading market data...")

    market_data = load_market_data()

    print(f"Loaded {len(market_data)} market-data rows.")

    print("Building market features...")

    features = build_features(market_data)

    print(f"Built {len(features)} feature rows.")

    print("Creating market_features table...")

    create_market_features_table()

    print("Saving features to PostgreSQL...")

    upsert_market_features(features)

    print("Verifying market_features...")

    verification = verify_market_features()

    print()
    print("Verification:")
    print(f"  Rows: {verification['row_count']}")
    print(f"  Tickers: {verification['ticker_count']}")
    print(f"  Start date: {verification['min_date']}")
    print(f"  End date: {verification['max_date']}")

    print()
    print("Market feature pipeline completed successfully.")


if __name__ == "__main__":
    main()