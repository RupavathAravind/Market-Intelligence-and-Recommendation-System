import pandas as pd
from sqlalchemy import text

from src.database.connection import engine


from src.features.columns import FEATURE_COLUMNS  # noqa: E402


def create_market_features_table() -> None:
    """
    Create the market_features table if it does not already exist.
    """

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS market_features (
                    ticker VARCHAR(10) NOT NULL,
                    date DATE NOT NULL,

                    return_1d DOUBLE PRECISION,
                    return_5d DOUBLE PRECISION,
                    return_20d DOUBLE PRECISION,
                    return_60d DOUBLE PRECISION,
                    return_252d DOUBLE PRECISION,

                    volatility_5d DOUBLE PRECISION,
                    volatility_20d DOUBLE PRECISION,
                    volatility_60d DOUBLE PRECISION,
                    volatility_252d DOUBLE PRECISION,

                    annualized_volatility_5d DOUBLE PRECISION,
                    annualized_volatility_20d DOUBLE PRECISION,
                    annualized_volatility_60d DOUBLE PRECISION,
                    annualized_volatility_252d DOUBLE PRECISION,

                    sma_20 DOUBLE PRECISION,
                    sma_50 DOUBLE PRECISION,
                    sma_200 DOUBLE PRECISION,

                    price_vs_sma20 DOUBLE PRECISION,
                    price_vs_sma50 DOUBLE PRECISION,
                    price_vs_sma200 DOUBLE PRECISION,

                    sma20_vs_sma50 DOUBLE PRECISION,
                    sma50_vs_sma200 DOUBLE PRECISION,

                    momentum_20d DOUBLE PRECISION,
                    momentum_60d DOUBLE PRECISION,
                    momentum_252d DOUBLE PRECISION,

                    volume_change_1d DOUBLE PRECISION,
                    volume_sma_20 DOUBLE PRECISION,
                    volume_ratio_20 DOUBLE PRECISION,
                    volume_zscore_20 DOUBLE PRECISION,

                    drawdown DOUBLE PRECISION,
                    max_drawdown_60d DOUBLE PRECISION,
                    max_drawdown_252d DOUBLE PRECISION,

                    correlation_spy_20 DOUBLE PRECISION,
                    correlation_spy_60 DOUBLE PRECISION,

                    beta_spy_20 DOUBLE PRECISION,
                    beta_spy_60 DOUBLE PRECISION,
                    beta_spy_252 DOUBLE PRECISION,

                    relative_return_spy_5 DOUBLE PRECISION,
                    relative_return_spy_20 DOUBLE PRECISION,
                    relative_return_spy_60 DOUBLE PRECISION,
                    relative_return_spy_252 DOUBLE PRECISION,

                    PRIMARY KEY (ticker, date),

                    CONSTRAINT fk_market_features_ticker
                        FOREIGN KEY (ticker)
                        REFERENCES assets(ticker)
                );

                CREATE INDEX IF NOT EXISTS idx_market_features_date
                    ON market_features(date);
                """
            )
        )

    print("market_features table is ready.")


def upsert_market_features(data: pd.DataFrame) -> None:
    """
    Insert or update calculated market features.

    Existing records are updated using (ticker, date)
    as the conflict key.
    """

    required_columns = {"ticker", "date", *FEATURE_COLUMNS}

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    records = data[
        ["ticker", "date", *FEATURE_COLUMNS]
    ].copy()

    records["date"] = pd.to_datetime(
        records["date"]
    ).dt.date

    records = records.astype(object).where(
        pd.notna(records),
        None
    )

    records = records.to_dict(
        orient="records"
    )

    if not records:
        return

    columns = ["ticker", "date", *FEATURE_COLUMNS]

    column_list = ",\n                    ".join(columns)

    value_list = ",\n                    ".join(
        f":{column}"
        for column in columns
    )

    update_list = ",\n                    ".join(
        f"{column} = EXCLUDED.{column}"
        for column in FEATURE_COLUMNS
    )

    query = text(
        f"""
        INSERT INTO market_features (
            {column_list}
        )
        VALUES (
            {value_list}
        )
        ON CONFLICT (ticker, date)
        DO UPDATE SET
            {update_list};
        """
    )

    with engine.begin() as connection:
        connection.execute(query, records)

    print(
        f"Upserted {len(records)} market-feature records "
        "into PostgreSQL."
    )


def load_market_features() -> pd.DataFrame:
    """
    Load all calculated market features from PostgreSQL.
    """

    columns = ["ticker", "date", *FEATURE_COLUMNS]

    query = text(
        f"""
        SELECT
            {", ".join(columns)}
        FROM market_features
        ORDER BY ticker, date
        """
    )

    with engine.connect() as connection:
        return pd.read_sql(query, connection)
    
def verify_market_features() -> dict:
    """
    Verify the market_features table contents.

    Returns:
        Dictionary containing row count, ticker count,
        and date range.
    """

    query = text("""
        SELECT
            COUNT(*) AS row_count,
            COUNT(DISTINCT ticker) AS ticker_count,
            MIN(date) AS min_date,
            MAX(date) AS max_date
        FROM market_features
    """)

    with engine.connect() as connection:
        result = connection.execute(query).mappings().one()

    return dict(result)