from datetime import date
from pydantic import BaseModel


class MarketData(BaseModel):
    ticker: str
    date: date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int


class MarketDataResponse(BaseModel):
    ticker: str
    count: int
    data: list[MarketData]
