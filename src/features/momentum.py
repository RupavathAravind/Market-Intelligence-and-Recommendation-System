import numpy as np
import pandas as pd


def calculate_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate risk-adjusted momentum scores.

    Expected columns:
        ticker
        date
        return_20d
        return_60d
        return_252d
        volatility_20d
        volatility_60d
        volatility_252d

    Returns:
        DataFrame containing:
            ticker
            date
            momentum_20d
            momentum_60d
            momentum_252d
    """

    required_columns = {
        "ticker",
        "date",
        "return_20d",
        "return_60d",
        "return_252d",
        "volatility_20d",
        "volatility_60d",
        "volatility_252d",
    }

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

    result["momentum_20d"] = (
        result["return_20d"]
        / (result["volatility_20d"] * np.sqrt(20))
    )

    result["momentum_60d"] = (
        result["return_60d"]
        / (result["volatility_60d"] * np.sqrt(60))
    )

    result["momentum_252d"] = (
        result["return_252d"]
        / (result["volatility_252d"] * np.sqrt(252))
    )

    return result[
        [
            "ticker",
            "date",
            "momentum_20d",
            "momentum_60d",
            "momentum_252d",
        ]
    ]