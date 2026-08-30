import numpy as np
import pandas as pd


def calculate_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate rolling and annualized volatility for each ticker.

    Expected columns:
        ticker
        date
        return_1d

    Returns:
        DataFrame containing:
            ticker
            date
            volatility_5d
            volatility_20d
            volatility_60d
            volatility_252d
            annualized_volatility_5d
            annualized_volatility_20d
            annualized_volatility_60d
            annualized_volatility_252d
    """

    required_columns = {"ticker", "date", "return_1d"}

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

    grouped_returns = result.groupby("ticker")["return_1d"]

    windows = [5, 20, 60, 252]

    for window in windows:
        volatility = grouped_returns.transform(
            lambda x: x.rolling(
                window=window,
                min_periods=window
            ).std(ddof=1)
        )

        result[f"volatility_{window}d"] = volatility

        result[f"annualized_volatility_{window}d"] = (
            volatility * np.sqrt(252)
        )

    return result[
        [
            "ticker",
            "date",
            "volatility_5d",
            "volatility_20d",
            "volatility_60d",
            "volatility_252d",
            "annualized_volatility_5d",
            "annualized_volatility_20d",
            "annualized_volatility_60d",
            "annualized_volatility_252d",
        ]
    ]