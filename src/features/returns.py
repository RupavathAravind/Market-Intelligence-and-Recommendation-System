import pandas as pd


def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate historical returns for each ticker.

    Expected columns:
        ticker
        date
        adj_close

    Returns:
        DataFrame with:
            ticker
            date
            return_1d
            return_5d
            return_20d
            return_60d
            return_252d
    """

    required_columns = {"ticker", "date", "adj_close"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = df.copy()

    result["date"] = pd.to_datetime(result["date"])

    # Ensure calculations happen in chronological order
    result = result.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Calculate returns independently for each ticker
    grouped_prices = result.groupby("ticker")["adj_close"]

    result["return_1d"] = grouped_prices.pct_change(1)
    result["return_5d"] = grouped_prices.pct_change(5)
    result["return_20d"] = grouped_prices.pct_change(20)
    result["return_60d"] = grouped_prices.pct_change(60)
    result["return_252d"] = grouped_prices.pct_change(252)

    return result[
        [
            "ticker",
            "date",
            "return_1d",
            "return_5d",
            "return_20d",
            "return_60d",
            "return_252d",
        ]
    ]