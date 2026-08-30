import pandas as pd

from src.features.returns import calculate_returns
from src.features.volatility import calculate_volatility
from src.features.trend import calculate_trend
from src.features.momentum import calculate_momentum
from src.features.volume import calculate_volume_features
from src.features.drawdown import calculate_drawdown
from src.features.cross_asset import calculate_cross_asset_features
from src.features.relative import calculate_relative_performance


def build_features(market_data: pd.DataFrame) -> pd.DataFrame:
    """
    Build the complete market feature dataset.

    Input:
        Raw market data containing:
            ticker
            date
            open
            high
            low
            close
            adj_close
            volume

    Output:
        DataFrame containing ticker/date plus all
        calculated market features.
    """

    # Ensure consistent ordering
    market_data = market_data.copy()

    market_data["date"] = pd.to_datetime(market_data["date"])

    market_data = market_data.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Returns
    # --------------------------------------------------

    returns = calculate_returns(market_data)

    # --------------------------------------------------
    # Volatility
    # --------------------------------------------------

    volatility_input = market_data[
        ["ticker", "date"]
    ].merge(
        returns,
        on=["ticker", "date"],
        how="left",
    )

    volatility = calculate_volatility(volatility_input)

    # --------------------------------------------------
    # Trend
    # --------------------------------------------------

    trend = calculate_trend(market_data)

    # --------------------------------------------------
    # Volume
    # --------------------------------------------------

    volume = calculate_volume_features(market_data)

    # --------------------------------------------------
    # Drawdown
    # --------------------------------------------------

    drawdown = calculate_drawdown(market_data)

    # --------------------------------------------------
    # Combine return + volatility
    # --------------------------------------------------

    momentum_input = returns.merge(
        volatility,
        on=["ticker", "date"],
        how="left",
    )

    momentum = calculate_momentum(momentum_input)

    # --------------------------------------------------
    # Cross-asset
    # --------------------------------------------------

    cross_asset = calculate_cross_asset_features(
        returns[
            [
                "ticker",
                "date",
                "return_1d",
            ]
        ]
    )

    # --------------------------------------------------
    # Relative performance
    # --------------------------------------------------

    relative = calculate_relative_performance(
        returns[
            [
                "ticker",
                "date",
                "return_5d",
                "return_20d",
                "return_60d",
                "return_252d",
            ]
        ]
    )

    # --------------------------------------------------
    # Combine everything
    # --------------------------------------------------

    features = market_data[
        ["ticker", "date"]
    ].copy()

    feature_tables = [
        returns,
        volatility,
        trend,
        momentum,
        volume,
        drawdown,
        cross_asset,
        relative,
    ]

    for table in feature_tables:
        features = features.merge(
            table,
            on=["ticker", "date"],
            how="left",
            validate="one_to_one",
        )

    return features