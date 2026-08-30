import pandas as pd


def calculate_drawdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate drawdown-related market features.

    Expected columns:
        ticker
        date
        adj_close

    Returns:
        DataFrame containing:
            ticker
            date
            drawdown
            max_drawdown_60d
            max_drawdown_252d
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

    # Running peak and current drawdown
    running_peak = grouped_prices.cummax()

    result["drawdown"] = (
        result["adj_close"] / running_peak - 1
    )

    def rolling_max_drawdown(prices, window):
        return prices.rolling(
            window=window,
            min_periods=window
        ).apply(
            lambda x: (x / x.cummax() - 1).min(),
            raw=False
        )

    # Maximum drawdown within each rolling window
    result["max_drawdown_60d"] = grouped_prices.transform(
        lambda x: rolling_max_drawdown(x, 60)
    )

    result["max_drawdown_252d"] = grouped_prices.transform(
        lambda x: rolling_max_drawdown(x, 252)
    )

    return result[
        [
            "ticker",
            "date",
            "drawdown",
            "max_drawdown_60d",
            "max_drawdown_252d",
        ]
    ]