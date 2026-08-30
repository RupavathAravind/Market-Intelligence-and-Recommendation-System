import pandas as pd


def calculate_cross_asset_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate rolling correlation and beta relative to SPY.

    Expected columns:
        ticker
        date
        return_1d

    Returns:
        DataFrame containing:
            ticker
            date
            correlation_spy_20
            correlation_spy_60
            beta_spy_20
            beta_spy_60
            beta_spy_252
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

    spy = (
        result[result["ticker"] == "SPY"]
        [["date", "return_1d"]]
        .rename(columns={"return_1d": "spy_return_1d"})
    )

    if spy.empty:
        raise ValueError("SPY data is required for cross-asset features.")

    result = result.merge(
        spy,
        on="date",
        how="left"
    )

    def calculate_group(group):
        asset_returns = group["return_1d"]
        spy_returns = group["spy_return_1d"]

        output = pd.DataFrame(index=group.index)

        output["correlation_spy_20"] = (
            asset_returns
            .rolling(20, min_periods=20)
            .corr(spy_returns)
        )

        output["correlation_spy_60"] = (
            asset_returns
            .rolling(60, min_periods=60)
            .corr(spy_returns)
        )

        covariance_20 = (
            asset_returns
            .rolling(20, min_periods=20)
            .cov(spy_returns)
        )

        variance_20 = (
            spy_returns
            .rolling(20, min_periods=20)
            .var(ddof=1)
        )

        output["beta_spy_20"] = covariance_20 / variance_20

        covariance_60 = (
            asset_returns
            .rolling(60, min_periods=60)
            .cov(spy_returns)
        )

        variance_60 = (
            spy_returns
            .rolling(60, min_periods=60)
            .var(ddof=1)
        )

        output["beta_spy_60"] = covariance_60 / variance_60

        covariance_252 = (
            asset_returns
            .rolling(252, min_periods=252)
            .cov(spy_returns)
        )

        variance_252 = (
            spy_returns
            .rolling(252, min_periods=252)
            .var(ddof=1)
        )

        output["beta_spy_252"] = covariance_252 / variance_252

        return output

    calculated = (
        result.groupby("ticker", group_keys=False)
        .apply(calculate_group, include_groups=False)
    )

    result = result.join(calculated)

    return result[
        [
            "ticker",
            "date",
            "correlation_spy_20",
            "correlation_spy_60",
            "beta_spy_20",
            "beta_spy_60",
            "beta_spy_252",
        ]
    ]