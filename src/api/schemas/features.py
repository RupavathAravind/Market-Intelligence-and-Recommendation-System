from datetime import date
from pydantic import BaseModel


class MarketFeatures(BaseModel):
    ticker: str
    date: date

    return_1d: float | None
    return_5d: float | None
    return_20d: float | None
    return_60d: float | None
    return_252d: float | None

    volatility_5d: float | None
    volatility_20d: float | None
    volatility_60d: float | None
    volatility_252d: float | None

    annualized_volatility_5d: float | None
    annualized_volatility_20d: float | None
    annualized_volatility_60d: float | None
    annualized_volatility_252d: float | None

    sma_20: float | None
    sma_50: float | None
    sma_200: float | None

    price_vs_sma20: float | None
    price_vs_sma50: float | None
    price_vs_sma200: float | None

    sma20_vs_sma50: float | None
    sma50_vs_sma200: float | None

    momentum_20d: float | None
    momentum_60d: float | None
    momentum_252d: float | None

    volume_change_1d: float | None
    volume_sma_20: float | None
    volume_ratio_20: float | None
    volume_zscore_20: float | None

    drawdown: float | None
    max_drawdown_60d: float | None
    max_drawdown_252d: float | None

    correlation_spy_20: float | None
    correlation_spy_60: float | None

    beta_spy_20: float | None
    beta_spy_60: float | None
    beta_spy_252: float | None

    relative_return_spy_5: float | None
    relative_return_spy_20: float | None
    relative_return_spy_60: float | None
    relative_return_spy_252: float | None
