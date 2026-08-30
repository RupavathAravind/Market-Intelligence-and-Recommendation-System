import pandas as pd


def calculate_relative_performance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate performance relative to SPY.

    Expected columns:
        ticker
        date
        return_5d
        return_20d
        return_60d
        return_252d

    Returns:
        DataFrame containing:
            ticker
            date
            relative_return_spy_5
            relative_return_spy_20
            relative_return_spy_60
            relative_return_spy_252
    """

    required_columns = {
        "ticker",
        "date",
        "return_5d",
        "return_20d",
        "return_60d",
        "return_252d",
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

    spy = (
        result[result["ticker"] == "SPY"]
        [
            [
                "date",
                "return_5d",
                "return_20d",
                "return_60d",
                "return_252d",
            ]
        ]
        .rename(
            columns={
                "return_5d": "spy_return_5d",
                "return_20d": "spy_return_20d",
                "return_60d": "spy_return_60d",
                "return_252d": "spy_return_252d",
            }
        )
    )

    if spy.empty:
        raise ValueError("SPY data is required for relative performance.")

    result = result.merge(
        spy,
        on="date",
        how="left"
    )

    result["relative_return_spy_5"] = (
        result["return_5d"] - result["spy_return_5d"]
    )

    result["relative_return_spy_20"] = (
        result["return_20d"] - result["spy_return_20d"]
    )

    result["relative_return_spy_60"] = (
        result["return_60d"] - result["spy_return_60d"]
    )

    result["relative_return_spy_252"] = (
        result["return_252d"] - result["spy_return_252d"]
    )

    return result[
        [
            "ticker",
            "date",
            "relative_return_spy_5",
            "relative_return_spy_20",
            "relative_return_spy_60",
            "relative_return_spy_252",
        ]
    ]