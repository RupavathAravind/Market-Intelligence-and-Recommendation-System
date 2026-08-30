from fastapi import APIRouter

from src.services.market_service import get_all_tickers


router = APIRouter(
    prefix="/stocks",
    tags=["Stocks"],
)


@router.get("")
def list_stocks():
    return {
        "stocks": get_all_tickers(),
    }
