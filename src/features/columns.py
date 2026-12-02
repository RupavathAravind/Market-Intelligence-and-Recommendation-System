"""Single source of truth for model feature column lists.

These lists are imported by the database layer, the training pipeline,
the recommendation engine and the research harness. Keeping them here
(with no database dependency) means research code and tests can run
without a configured PostgreSQL connection.
"""

# The 40 features stored in market_features and used by the production
# XGBoost ranker (models/xgboost_ranker.json).
FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_20d",
    "return_60d",
    "return_252d",
    "volatility_5d",
    "volatility_20d",
    "volatility_60d",
    "volatility_252d",
    "annualized_volatility_5d",
    "annualized_volatility_20d",
    "annualized_volatility_60d",
    "annualized_volatility_252d",
    "sma_20",
    "sma_50",
    "sma_200",
    "price_vs_sma20",
    "price_vs_sma50",
    "price_vs_sma200",
    "sma20_vs_sma50",
    "sma50_vs_sma200",
    "momentum_20d",
    "momentum_60d",
    "momentum_252d",
    "volume_change_1d",
    "volume_sma_20",
    "volume_ratio_20",
    "volume_zscore_20",
    "drawdown",
    "max_drawdown_60d",
    "max_drawdown_252d",
    "correlation_spy_20",
    "correlation_spy_60",
    "beta_spy_20",
    "beta_spy_60",
    "beta_spy_252",
    "relative_return_spy_5",
    "relative_return_spy_20",
    "relative_return_spy_60",
    "relative_return_spy_252",
]

# Features excluded from the "clean" research feature set, with reasons.
EXCLUDED_FROM_CLEAN = {
    # Raw price / volume levels are non-stationary and differ by orders of
    # magnitude between tickers, so trees can use them as ticker
    # identifiers. Adjusted-close levels also change retroactively after
    # each dividend, so they are not reproducible.
    "sma_20": "raw price level",
    "sma_50": "raw price level",
    "sma_200": "raw price level",
    "volume_sma_20": "raw volume level",
    # Exact linear copies of volatility_* (multiplied by sqrt(252)).
    "annualized_volatility_5d": "duplicate of volatility_5d",
    "annualized_volatility_20d": "duplicate of volatility_20d",
    "annualized_volatility_60d": "duplicate of volatility_60d",
    "annualized_volatility_252d": "duplicate of volatility_252d",
    # Drawdown from the running peak since the dataset start: its value
    # depends on where the downloaded history begins.
    "drawdown": "depends on dataset start date",
}

CLEAN_FEATURE_COLUMNS = [
    column for column in FEATURE_COLUMNS if column not in EXCLUDED_FROM_CLEAN
]
