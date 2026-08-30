import pandas as pd
from xgboost import XGBRanker
from sqlalchemy import text

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS


MODEL_PATH = "models/xgboost_ranker.json"
MODEL_VERSION = "xgboost_ranker_v1"


def load_latest_features():
    columns = ", ".join(FEATURE_COLUMNS)

    query = f"""
        SELECT
            ticker,
            date,
            {columns}
        FROM market_features
        WHERE date = (
            SELECT MAX(date)
            FROM market_features
        )
        ORDER BY ticker
    """

    return pd.read_sql(query, engine)


def load_model():
    model = XGBRanker()
    model.load_model(MODEL_PATH)
    return model


def assign_recommendation(rank, total_assets):
    if rank <= 2:
        return "STRONG_BUY"

    if rank <= 5:
        return "BUY"

    if rank <= 10:
        return "HOLD"

    return "AVOID"


def build_recommendations():
    df = load_latest_features()

    if df.empty:
        raise ValueError(
            "No market features available."
        )

    df = df.dropna(
        subset=FEATURE_COLUMNS
    ).copy()

    if df.empty:
        raise ValueError(
            "No assets have complete features "
            "for the latest date."
        )

    model = load_model()

    df["ranking_score"] = model.predict(
        df[FEATURE_COLUMNS]
    )

    # Highest score = best predicted relative performance.
    df = df.sort_values(
        "ranking_score",
        ascending=False,
    ).reset_index(drop=True)

    df["rank"] = (
        df.index + 1
    )

    total_assets = len(df)

    df["recommendation"] = df["rank"].apply(
        lambda rank: assign_recommendation(
            rank,
            total_assets,
        )
    )

    # Percentile-style confidence.
    if total_assets > 1:
        df["confidence"] = (
            1
            - (
                (df["rank"] - 1)
                / (total_assets - 1)
            )
        )
    else:
        df["confidence"] = 1.0

    df["model_version"] = MODEL_VERSION

    return df[
        [
            "ticker",
            "date",
            "ranking_score",
            "rank",
            "recommendation",
            "confidence",
            "model_version",
        ]
    ]


def create_recommendations_table():

    create_sql = """
        CREATE TABLE IF NOT EXISTS recommendations (
            ticker VARCHAR(10) NOT NULL,
            date DATE NOT NULL,
            ranking_score DOUBLE PRECISION NOT NULL,
            rank INTEGER NOT NULL,
            recommendation VARCHAR(20) NOT NULL,
            confidence DOUBLE PRECISION NOT NULL,
            model_version VARCHAR(50) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (ticker, date, model_version)
        );
    """

    with engine.begin() as connection:
        connection.execute(
            text(create_sql)
        )


def save_recommendations(df):

    create_recommendations_table()

    with engine.begin() as connection:

        for _, row in df.iterrows():

            connection.execute(
                text(
                    """
                    INSERT INTO recommendations (
                        ticker,
                        date,
                        ranking_score,
                        rank,
                        recommendation,
                        confidence,
                        model_version
                    )
                    VALUES (
                        :ticker,
                        :date,
                        :ranking_score,
                        :rank,
                        :recommendation,
                        :confidence,
                        :model_version
                    )
                    ON CONFLICT (
                        ticker,
                        date,
                        model_version
                    )
                    DO UPDATE SET
                        ranking_score =
                            EXCLUDED.ranking_score,
                        rank =
                            EXCLUDED.rank,
                        recommendation =
                            EXCLUDED.recommendation,
                        confidence =
                            EXCLUDED.confidence,
                        created_at =
                            CURRENT_TIMESTAMP
                    """
                ),
                {
                    "ticker": row["ticker"],
                    "date": row["date"],
                    "ranking_score": float(
                        row["ranking_score"]
                    ),
                    "rank": int(row["rank"]),
                    "recommendation": row[
                        "recommendation"
                    ],
                    "confidence": float(
                        row["confidence"]
                    ),
                    "model_version": row[
                        "model_version"
                    ],
                },
            )


def generate_and_save_recommendations():

    recommendations = build_recommendations()

    save_recommendations(
        recommendations
    )

    return recommendations
