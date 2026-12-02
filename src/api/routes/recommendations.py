from fastapi import APIRouter, HTTPException, Path, Query

from src.services.recommendation_service import (
    get_latest_recommendations,
    get_latest_recommendation,
    explain_recommendation,
    refresh_recommendations,
)

from src.api.schemas.recommendations import (
    Recommendation,
    RecommendationExplanation,
    RecommendationResponse,
)

router = APIRouter(
    prefix="/recommendations",
    tags=["Recommendations"],
)


def _serialize_recommendations(data):
    records = data.to_dict(
        orient="records"
    )

    for record in records:
        if record["date"] is not None:
            record["date"] = str(record["date"])

        if record["created_at"] is not None:
            record["created_at"] = str(
                record["created_at"]
            )

    return {
        "count": len(records),
        "data": records,
    }


@router.get(
    "",
    response_model=RecommendationResponse,
)
def list_recommendations():
    data = get_latest_recommendations()

    return _serialize_recommendations(data)


@router.post(
    "/refresh",
    response_model=RecommendationResponse,
    summary="Refresh recommendations",
)
def refresh():
    try:
        data = refresh_recommendations()
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to refresh recommendations.",
        ) from error

    return _serialize_recommendations(data)


@router.get(
    "/{ticker}/explanation",
    response_model=RecommendationExplanation,
    summary="Explain a recommendation",
)
def recommendation_explanation(
    ticker: str = Path(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol.",
    ),
    top_k: int = Query(
        default=10,
        ge=1,
        le=20,
        description="Number of top model features to return.",
    ),
):
    result = explain_recommendation(
        ticker=ticker,
        top_k=top_k,
    )

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No recommendation found "
                f"for ticker '{ticker.upper()}'."
            ),
        )

    if result["feature_row"] is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No features found for ticker "
                f"'{ticker.upper()}'."
            ),
        )

    recommendation_data = result["recommendation"]
    feature_row = result["feature_row"]

    return {
        "ticker": ticker.upper(),
        "date": feature_row["date"],
        "recommendation": recommendation_data[
            "recommendation"
        ],
        "rank": recommendation_data["rank"],
        "ranking_score": result["ranking_score"],
        "base_score": result["base_score"],
        "model_version": recommendation_data["model_version"],
        "top_features": result["top_features"],
    }


@router.get(
    "/{ticker}",
    response_model=Recommendation,
)
def recommendation(
    ticker: str = Path(
        ...,
        min_length=1,
        max_length=10,
        description="Stock ticker symbol.",
    ),
):
    result = get_latest_recommendation(
        ticker
    )

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No recommendation found "
                f"for ticker '{ticker.upper()}'."
            ),
        )

    if result["date"] is not None:
        result["date"] = str(
            result["date"]
        )

    if result["created_at"] is not None:
        result["created_at"] = str(
            result["created_at"]
        )

    return result
