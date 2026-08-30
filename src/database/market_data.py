import pandas as pd
from sqlalchemy import text

from src.database.connection import engine


def upsert_market_data(data: pd.DataFrame) -> None:
    """
    Insert or update market data in PostgreSQL.

    Existing records are updated using (ticker, date) as the conflict key.
    """

    records = data.copy()

    records["date"] = pd.to_datetime(records["date"]).dt.date

    records = records.to_dict(orient="records")

    if not records:
        return

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                INSERT INTO market_data (
                    ticker,
                    date,
                    open,
                    high,
                    low,
                    close,
                    adj_close,
                    volume
                )
                VALUES (
                    :ticker,
                    :date,
                    :open,
                    :high,
                    :low,
                    :close,
                    :adj_close,
                    :volume
                )
                ON CONFLICT (ticker, date)
                DO UPDATE SET
                    open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    adj_close = EXCLUDED.adj_close,
                    volume = EXCLUDED.volume;
                """
            ),
            records,
        )

    print(f"Upserted {len(records)} market-data records into PostgreSQL.")


def load_market_data() -> pd.DataFrame:
    """
    Load all market data from PostgreSQL.

    Returns:
        DataFrame containing all rows from market_data.
    """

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
        ORDER BY ticker, date
    """)

    with engine.connect() as connection:
        return pd.read_sql(query, connection)