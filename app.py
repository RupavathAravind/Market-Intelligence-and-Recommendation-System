"""Streamlit dashboard for the Market Intelligence REST API."""

import pandas as pd
import streamlit as st

from src.dashboard.api_client import (
    DEFAULT_API_BASE_URL,
    ApiClientError,
    get_explanation,
    get_market_data,
    get_recommendations,
    get_stocks,
)
from src.dashboard.research_view import research_section


RESEARCH_CAVEAT = (
    "Research finding: in out-of-sample testing (2015–2026) the model's "
    "rankings tracked asset volatility (≈0.7 correlation) and showed no "
    "risk-adjusted edge over simple rules. Treat these rankings as a "
    "volatility/momentum-tilted ordering, not as buy/sell advice. "
    "See 'Backtest & Research' for the evidence."
)


st.set_page_config(
    page_title="Market Intelligence Dashboard",
    page_icon="📈",
    layout="wide",
)


@st.cache_data(ttl=300)
def load_stocks(api_base_url: str) -> list[str]:
    """Load the stock universe, which changes relatively infrequently."""
    return get_stocks(api_base_url)


def show_api_error(error: ApiClientError) -> None:
    """Render API failures as clear dashboard messages."""
    if error.status_code == 404:
        st.warning(f"Not found: {error}")
    elif error.status_code == 422:
        st.warning(f"Invalid request: {error}")
    elif error.status_code is None:
        st.error(str(error))
    else:
        st.error(f"API error ({error.status_code}): {error}")


def recommendations_section(api_base_url: str) -> None:
    st.header("Recommendations")
    st.caption(
        "Latest model rankings. Confidence is a rank percentile, "
        "not a calibrated probability."
    )
    st.info(RESEARCH_CAVEAT)

    try:
        recommendations = get_recommendations(api_base_url)
    except ApiClientError as error:
        show_api_error(error)
        return

    table = pd.DataFrame(recommendations)
    recommendation_dates = table["date"].dropna().unique()

    if len(recommendation_dates) == 1:
        st.subheader(
            f"Recommendation date: {recommendation_dates[0]}"
        )

    columns = [
        "ticker",
        "date",
        "rank",
        "recommendation",
        "ranking_score",
        "confidence",
        "model_version",
    ]

    st.dataframe(
        table[columns],
        hide_index=True,
        width="stretch",
    )

    st.subheader("How to interpret recommendations")
    st.markdown(
        """
**STRONG_BUY**  
Ranks 1–2. These are the highest-ranked assets according to the model.

**BUY**  
Ranks 3–5. These are highly ranked assets according to the model.

**HOLD**  
Ranks 6–10. These are middle-ranked assets without a strong positive or
negative ranking signal.

**AVOID**  
Ranks 11+. These are the lowest-ranked assets according to the model.

These labels are relative ranking categories produced by the model. They are
not guarantees of future returns.

The labels represent the model's cross-sectional ranking of the available
assets. The current system does not produce a STRONG_SELL category.
"""
    )


def stock_explorer_section(
    api_base_url: str,
    ticker: str,
) -> None:
    st.header("Stock Explorer")
    st.caption(f"Latest 100 market observations for {ticker}.")

    try:
        observations = get_market_data(
            ticker,
            api_base_url=api_base_url,
            limit=100,
        )
    except ApiClientError as error:
        show_api_error(error)
        return

    market_data = pd.DataFrame(observations)
    market_data["date"] = pd.to_datetime(market_data["date"])
    market_data = market_data.sort_values("date")

    st.line_chart(
        market_data.set_index("date")["close"],
        y_label="Close Price",
    )

    latest = market_data.iloc[-1]
    st.subheader("Latest Market Observation")
    st.dataframe(
        latest.to_frame().T,
        hide_index=True,
        width="stretch",
    )


def model_insights_section(
    api_base_url: str,
    ticker: str,
) -> None:
    st.header("Model Insights")
    top_k = st.slider(
        "Number of features",
        min_value=1,
        max_value=20,
        value=10,
    )

    try:
        explanation = get_explanation(
            ticker,
            api_base_url=api_base_url,
            top_k=top_k,
        )
    except ApiClientError as error:
        show_api_error(error)
        return

    first, second, third = st.columns(3)
    first.metric("Recommendation", explanation["recommendation"])
    second.metric("Rank", explanation["rank"])
    third.metric(
        "Ranking Score",
        f"{explanation['ranking_score']:.4f}",
    )
    st.caption(f"Model version: {explanation['model_version']}")

    st.subheader("Why this score? Per-prediction feature contributions")
    st.caption(
        "SHAP contributions for this ticker's latest score: positive "
        "values pushed the score up, negative values pushed it down. "
        f"Base score {explanation['base_score']:.4f} + all contributions "
        f"= ranking score {explanation['ranking_score']:.4f}. "
        "Across all out-of-sample predictions, volatility features are the "
        "largest drivers of the score (see Backtest & Research)."
    )

    contributions = pd.DataFrame(explanation["top_features"])
    st.bar_chart(
        contributions.set_index("feature_name")["contribution"],
        horizontal=True,
    )
    st.dataframe(
        contributions[
            [
                "feature_name",
                "feature_value",
                "contribution",
                "feature_importance",
            ]
        ],
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    st.title("Market Intelligence Dashboard")
    st.write("ML-powered market analysis and recommendation system.")

    st.sidebar.header("Dashboard Controls")
    api_base_url = st.sidebar.text_input(
        "API base URL",
        value=DEFAULT_API_BASE_URL,
    )

    if st.sidebar.button("Refresh dashboard data"):
        st.cache_data.clear()
        st.rerun()

    section = st.radio(
        "Dashboard section",
        options=[
            "Recommendations",
            "Stock Explorer",
            "Model Insights",
            "Backtest & Research",
        ],
        horizontal=True,
    )

    # The research view reads reports/ from disk and works without the API.
    if section == "Backtest & Research":
        research_section()
        return

    try:
        stocks = load_stocks(api_base_url)
    except ApiClientError as error:
        show_api_error(error)
        return

    if not stocks:
        st.warning("The API returned an empty stock universe.")
        return

    ticker = st.sidebar.selectbox(
        "Ticker",
        options=stocks,
    )

    if section == "Recommendations":
        recommendations_section(api_base_url)
    elif section == "Stock Explorer":
        stock_explorer_section(api_base_url, ticker)
    else:
        model_insights_section(api_base_url, ticker)


if __name__ == "__main__":
    main()
