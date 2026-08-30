import pandas as pd


def calculate_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate moving averages and trend-relative features.

    Expected columns:
        ticker
        date
        adj_close

    Returns:
        DataFrame containing:
            ticker
            date
            sma_20
            sma_50
            sma_200
            price_vs_sma20
            price_vs_sma50
            price_vs_sma200
            sma20_vs_sma50
            sma50_vs_sma200
    """

    required_columns = {"ticker", "date", "adj_close"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = df.copy()

    result["date"] = pd.to_datetime(result["date"])

    result = result.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    grouped_prices = result.groupby("ticker")["adj_close"]

    # Moving averages
    for window in [20, 50, 200]:
        result[f"sma_{window}"] = grouped_prices.transform(
            lambda x: x.rolling(
                window=window,
                min_periods=window
            ).mean()
        )

    # Price relative to moving averages
    result["price_vs_sma20"] = (
        result["adj_close"] / result["sma_20"] - 1
    )

    result["price_vs_sma50"] = (
        result["adj_close"] / result["sma_50"] - 1
    )

    result["price_vs_sma200"] = (
        result["adj_close"] / result["sma_200"] - 1
    )

    # Moving-average relationships
    result["sma20_vs_sma50"] = (
        result["sma_20"] / result["sma_50"] - 1
    )

    result["sma50_vs_sma200"] = (
        result["sma_50"] / result["sma_200"] - 1
    )

    return result[
        [
            "ticker",
            "date",
            "sma_20",
            "sma_50",
            "sma_200",
            "price_vs_sma20",
            "price_vs_sma50",
            "price_vs_sma200",
            "sma20_vs_sma50",
            "sma50_vs_sma200",
        ]
    ]