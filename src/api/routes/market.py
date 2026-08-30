from fastapi import APIRouter, HTTPException, Query, Path

from src.services.market_service import get_market_data
from src.api.schemas.market import MarketDataResponse


router = APIRouter(
    prefix="/market",
    tags=["Market Data"],
)


@router.get(
    "/{ticker}",
    response_model=MarketDataResponse,
)
def market_data(
    ticker: str = Path(
    ...,
    min_length=1,
    max_length=10,
    description="Stock ticker symbol.",
),
    limit: int = Query(
        default=100,
        ge=1,
        le=1000,
    ),
):
    data = get_market_data(
        ticker=ticker,
        limit=limit,
    )

    if data.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No market data found for ticker '{ticker.upper()}'.",
        )

    records = data.to_dict(
        orient="records"
    )

    for record in records:
        if record["date"] is not None:
            record["date"] = str(
                record["date"]
            )

    return {
        "ticker": ticker.upper(),
        "count": len(records),
        "data": records,
    }
