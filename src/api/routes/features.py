from fastapi import APIRouter, HTTPException, Path

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS
from sqlalchemy import text
from src.api.schemas.features import MarketFeatures


router = APIRouter(
    prefix="/features",
    tags=["Features"],
)


@router.get(
    "/{ticker}",
    response_model=MarketFeatures,
)
def get_features(
    ticker: str = Path(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol.",
    ),
):
    columns = ", ".join(
        ["ticker", "date", *FEATURE_COLUMNS]
    )

    query = text(
        f"""
        SELECT
            {columns}
        FROM market_features
        WHERE ticker = :ticker
        ORDER BY date DESC
        LIMIT 1
        """
    )

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {"ticker": ticker.upper()},
        ).mappings().first()

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"No features found for ticker '{ticker.upper()}'.",
        )

    return dict(result)
