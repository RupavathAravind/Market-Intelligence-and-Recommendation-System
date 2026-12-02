import pandas as pd
from sqlalchemy import text

from src.database.connection import engine


from src.features.columns import FEATURE_COLUMNS  # noqa: E402


def load_market_features():
    query = """
        SELECT
            ticker,
            date,
            close,
            {features}
        FROM market_features
        ORDER BY ticker, date
    """.format(
        features=", ".join(FEATURE_COLUMNS)
    )

    # market_features does not contain close, so retrieve it separately.
    query = """
        SELECT
            mf.ticker,
            mf.date,
            md.close,
            md.adj_close,
            {features}
        FROM market_features mf
        JOIN market_data md
          ON mf.ticker = md.ticker
         AND mf.date = md.date
        ORDER BY mf.ticker, mf.date
    """.format(
        features=", ".join(f"mf.{column}" for column in FEATURE_COLUMNS)
    )

    return pd.read_sql(query, engine)


def build_training_dataset():
    df = load_market_features()

    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    # Use adjusted close consistently with the feature set.
    df["adj_close"] = pd.to_numeric(
        df["adj_close"],
        errors="coerce",
    )

    # Future adjusted close five trading rows ahead.
    df["future_adj_close_5d"] = (
        df.groupby("ticker")["adj_close"].shift(-5)
    )

    # Date corresponding to the future target endpoint.
    df["target_end_date"] = (
        df.groupby("ticker")["date"].shift(-5)
    )

    # Target: 5-trading-day forward close-to-close return.
    df["target_return_5d"] = (
        df["future_adj_close_5d"]
        / df["adj_close"]
    ) - 1.0

    # Rows without a future 5-day price cannot be used for training.
    df = df.dropna(subset=["target_return_5d"]).copy()

    columns = [
        "ticker",
        "date",
        *FEATURE_COLUMNS,
        "target_return_5d",
    ]

    return df[columns]


def create_training_table():
    columns_sql = ",\n".join(
        f"{column} DOUBLE PRECISION" for column in FEATURE_COLUMNS
    )

    create_sql = f"""
        CREATE TABLE IF NOT EXISTS recommendation_training_data (
            ticker VARCHAR(10) NOT NULL,
            date DATE NOT NULL,
            {columns_sql},
            target_return_5d DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (ticker, date)
        );
    """

    with engine.begin() as connection:
        connection.execute(text(create_sql))


def save_training_dataset(df):
    create_training_table()

    with engine.begin() as connection:
        connection.execute(
            text("TRUNCATE TABLE recommendation_training_data")
        )

    df.to_sql(
        "recommendation_training_data",
        engine,
        if_exists="append",
        index=False,
        method="multi",
    )


def build_and_save_training_dataset():
    df = build_training_dataset()
    save_training_dataset(df)

    return df
