import pandas as pd


def calculate_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate volume-based market features.

    Expected columns:
        ticker
        date
        volume

    Returns:
        DataFrame containing:
            ticker
            date
            volume_change_1d
            volume_sma_20
            volume_ratio_20
            volume_zscore_20
    """

    required_columns = {"ticker", "date", "volume"}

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

    grouped_volume = result.groupby("ticker")["volume"]

    result["volume_change_1d"] = grouped_volume.pct_change(1)

    result["volume_sma_20"] = grouped_volume.transform(
        lambda x: x.rolling(
            window=20,
            min_periods=20
        ).mean()
    )

    volume_std_20 = grouped_volume.transform(
        lambda x: x.rolling(
            window=20,
            min_periods=20
        ).std(ddof=1)
    )

    result["volume_ratio_20"] = (
        result["volume"] / result["volume_sma_20"]
    )

    result["volume_zscore_20"] = (
        (result["volume"] - result["volume_sma_20"])
        / volume_std_20
    )

    return result[
        [
            "ticker",
            "date",
            "volume_change_1d",
            "volume_sma_20",
            "volume_ratio_20",
            "volume_zscore_20",
        ]
    ]
    