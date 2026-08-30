import pandas as pd
from sqlalchemy import text

from src.database.connection import engine


def get_all_tickers() -> list[str]:
    query = text("""
        SELECT DISTINCT ticker
        FROM market_data
        ORDER BY ticker
    """)

    with engine.connect() as connection:
        result = connection.execute(query)

    return [row[0] for row in result]


def get_market_data(
    ticker: str,
    limit: int = 100,
) -> pd.DataFrame:
    query = text("""
        SELECT
            ticker,
            date,
            open,
            high,
            low,
            close,
            adj_close,
            volume
        FROM market_data
        WHERE ticker = :ticker
        ORDER BY date DESC
        LIMIT :limit
    """)

    with engine.connect() as connection:
        return pd.read_sql(
            query,
            connection,
            params={
                "ticker": ticker.upper(),
                "limit": limit,
            },
        )