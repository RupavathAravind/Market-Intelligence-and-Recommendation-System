import pandas as pd
import xgboost as xgb
from sqlalchemy import text

from src.database.connection import engine
from src.recommendation.engine import (
    generate_and_save_recommendations,
    load_model,
)
from src.recommendation.model import FEATURE_COLUMNS


def refresh_recommendations() -> pd.DataFrame:
    """Generate and persist recommendations from the latest feature set."""
    generate_and_save_recommendations()

    return get_latest_recommendations()


def get_latest_recommendations() -> pd.DataFrame:
    query = text("""
        SELECT
            ticker,
            date,
            ranking_score,
            rank,
            recommendation,
            confidence,
            model_version,
            created_at
        FROM recommendations
        WHERE date = (
            SELECT MAX(date)
            FROM recommendations
        )
        ORDER BY rank
    """)

    with engine.connect() as connection:
        return pd.read_sql(
            query,
            connection,
        )


def get_latest_recommendation(
    ticker: str,
) -> dict | None:
    query = text("""
        SELECT
            ticker,
            date,
            ranking_score,
            rank,
            recommendation,
            confidence,
            model_version,
            created_at
        FROM recommendations
        WHERE ticker = :ticker
        ORDER BY date DESC
        LIMIT 1
    """)

    with engine.connect() as connection:
        result = connection.execute(
            query,
            {"ticker": ticker.upper()},
        ).mappings().first()

    if result is None:
        return None

    return dict(result)


def get_latest_feature_row(
    ticker: str,
) -> dict | None:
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
        return None

    return dict(result)


def explain_recommendation(
    ticker: str,
    top_k: int,
) -> dict | None:
    """Return the latest recommendation and its model-input explanation."""
    recommendation = get_latest_recommendation(ticker)

    if recommendation is None:
        return None

    feature_row = get_latest_feature_row(ticker)

    if feature_row is None:
        return {
            "recommendation": recommendation,
            "feature_row": None,
        }

    feature_frame = pd.DataFrame(
        [feature_row],
        columns=FEATURE_COLUMNS,
    ).astype(float)

    model = load_model()
    ranking_score = float(
        model.predict(feature_frame)[0]
    )

    # Per-prediction SHAP contributions (TreeSHAP, computed natively by
    # XGBoost). For this ticker: base_score + sum(contributions) equals
    # ranking_score exactly, so each value says how much that feature
    # pushed *this* score up or down.
    contributions = model.get_booster().predict(
        xgb.DMatrix(feature_frame),
        pred_contribs=True,
    )[0]
    base_score = float(contributions[-1])

    importances = model.feature_importances_
    top_features = []

    for feature_name, contribution, importance in zip(
        FEATURE_COLUMNS,
        contributions[:-1],
        importances,
    ):
        feature_value = feature_row[feature_name]

        if pd.isna(feature_value):
            continue

        top_features.append(
            {
                "feature_name": feature_name,
                "feature_value": float(feature_value),
                "contribution": float(contribution),
                "feature_importance": float(importance),
            }
        )

    top_features.sort(
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )

    return {
        "recommendation": recommendation,
        "feature_row": feature_row,
        "ranking_score": ranking_score,
        "base_score": base_score,
        "top_features": top_features[:top_k],
    }
