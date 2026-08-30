import pandas as pd


REQUIRED_COLUMNS = [
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]


def validate_market_data(data: pd.DataFrame) -> None:
    """
    Validate the structure and basic integrity of market data.
    """

    # Check required columns
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check for empty dataset
    if data.empty:
        raise ValueError("Market data is empty")

    # Check for missing values
    missing_values = data[REQUIRED_COLUMNS].isnull().sum()

    if missing_values.any():
        raise ValueError(
            f"Missing values found:\n{missing_values[missing_values > 0]}"
        )

    # Check OHLC relationships
    invalid_prices = (
        (data["high"] < data["low"])
        | (data["high"] < data["open"])
        | (data["high"] < data["close"])
        | (data["low"] > data["open"])
        | (data["low"] > data["close"])
    )

    if invalid_prices.any():
        raise ValueError(
            f"Found {invalid_prices.sum()} rows with invalid OHLC relationships"
        )

    # Check for duplicate ticker/date combinations
    duplicates = data.duplicated(
        subset=["ticker", "date"]
    )

    if duplicates.any():
        raise ValueError(
            f"Found {duplicates.sum()} duplicate ticker/date records"
        )

    print("Market data validation passed.")