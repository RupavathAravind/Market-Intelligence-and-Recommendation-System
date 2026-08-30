from fastapi import FastAPI

from src.api.routes.stocks import router as stocks_router
from src.api.routes.market import router as market_router
from src.api.routes.features import router as features_router
from src.api.routes.recommendations import router as recommendations_router

app = FastAPI(
    title="Market Intelligence API",
    description="REST API for market data and ML-powered recommendations.",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "market-intelligence-api",
    }


app.include_router(stocks_router)
app.include_router(market_router)
app.include_router(features_router)
app.include_router(recommendations_router)