from src.ingestion.market_data import update_market_data


def main():
    data = update_market_data()

    print()
    print("Market data update completed.")
    print(f"Rows: {len(data)}")
    print(f"Assets: {data['ticker'].nunique()}")
    print(f"Date range: {data['date'].min().date()} to {data['date'].max().date()}")


if __name__ == "__main__":
    main()