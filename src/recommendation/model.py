import pandas as pd
from pathlib import Path

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.database.connection import engine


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

TARGET_COLUMN = "target_return_5d"

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgboost_5d_return.json"


def load_training_data():
    query = """
        SELECT
            ticker,
            date,
            {features},
            {target}
        FROM recommendation_training_data
        ORDER BY date, ticker
    """.format(
        features=", ".join(FEATURE_COLUMNS),
        target=TARGET_COLUMN,
    )

    return pd.read_sql(query, engine)


def prepare_data(df):
    df = df.copy()

    # Remove rows where any feature or target is unavailable.
    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return df, X, y


def chronological_split(df, X, y):
    dates = sorted(df["date"].unique())

    split_date = pd.Timestamp("2026-01-01").date()

    train_mask = df["date"] < split_date
    validation_mask = df["date"] >= split_date

    X_train = X.loc[train_mask]
    y_train = y.loc[train_mask]

    X_validation = X.loc[validation_mask]
    y_validation = y.loc[validation_mask]

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
    )


def train_model():
    df = load_training_data()

    print(f"Loaded {len(df)} training rows.")

    df, X, y = prepare_data(df)

    print(f"Rows after removing missing values: {len(df)}")

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
    ) = chronological_split(df, X, y)

    print(f"Training rows: {len(X_train)}")
    print(f"Validation rows: {len(X_validation)}")

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_validation, y_validation)
        ],
        verbose=False,
    )

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(
        y_validation,
        predictions,
    )

    rmse = mean_squared_error(
        y_validation,
        predictions,
    ) ** 0.5

    print("\nValidation Results")
    print("------------------")
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model.save_model(MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")

    return model
