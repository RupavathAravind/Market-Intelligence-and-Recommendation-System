from datetime import date as Date, datetime
from pydantic import BaseModel, Field


class Recommendation(BaseModel):
    ticker: str
    date: Date
    ranking_score: float
    rank: int
    recommendation: str
    confidence: float = Field(
        description="Rank percentile, not a calibrated probability.",
        ge=0.0,
        le=1.0,
    )
    model_version: str
    created_at: datetime


class RecommendationResponse(BaseModel):
    count: int
    data: list[Recommendation]


class FeatureImportance(BaseModel):
    feature_name: str = Field(
        description="Name of the model input feature."
    )
    feature_value: float = Field(
        description="Latest value supplied to the ranking model."
    )
    contribution: float = Field(
        description=(
            "Per-prediction SHAP contribution: how much this feature "
            "raised (+) or lowered (-) this ticker's ranking score "
            "relative to the model's base score."
        ),
    )
    feature_importance: float = Field(
        ge=0.0,
        description=(
            "Native XGBoost global feature importance. This is not "
            "a per-prediction contribution."
        ),
    )


class RecommendationExplanation(BaseModel):
    ticker: str = Field(
        description="Ticker symbol for the explained recommendation."
    )
    date: Date = Field(
        description="Date of the feature row scored by the model."
    )
    recommendation: str = Field(
        description="Latest stored recommendation label."
    )
    rank: int = Field(
        ge=1,
        description="Latest stored cross-sectional rank."
    )
    ranking_score: float = Field(
        description="Score produced by the current ranking model."
    )
    model_version: str = Field(
        description="Version identifier saved with the recommendation."
    )
    base_score: float = Field(
        description=(
            "Model's expected score before any feature contributions. "
            "base_score + sum of all contributions = ranking_score."
        )
    )
    top_features: list[FeatureImportance] = Field(
        description=(
            "Model inputs with the largest per-prediction SHAP "
            "contributions (by absolute value) for this ticker."
        )
    )
