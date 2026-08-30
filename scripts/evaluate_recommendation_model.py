import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS, TARGET_COLUMN


MODEL_PATH = "models/xgboost_5d_return.json"
VALIDATION_START = "2026-01-01"


def load_validation_data():
    columns = ", ".join(FEATURE_COLUMNS)

    query = f"""
        SELECT
            ticker,
            date,
            {columns},
            {TARGET_COLUMN}
        FROM recommendation_training_data
        WHERE date >= '{VALIDATION_START}'
        ORDER BY date, ticker
    """

    return pd.read_sql(query, engine)


def main():
    print("Evaluating recommendation model...")

    df = load_validation_data()

    print(f"Loaded {len(df)} validation rows.")

    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    ).copy()

    print(f"Usable validation rows: {len(df)}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    model = XGBRegressor()
    model.load_model(MODEL_PATH)

    df["predicted_return_5d"] = model.predict(X)

    mae = mean_absolute_error(
        y,
        df["predicted_return_5d"]
    )

    rmse = mean_squared_error(
        y,
        df["predicted_return_5d"]
    ) ** 0.5

    pearson = df[
        ["predicted_return_5d", TARGET_COLUMN]
    ].corr().iloc[0, 1]

    spearman = df[
        ["predicted_return_5d", TARGET_COLUMN]
    ].corr(method="spearman").iloc[0, 1]

    direction_actual = np.sign(y)
    direction_predicted = np.sign(
        df["predicted_return_5d"]
    )

    directional_accuracy = (
        direction_actual == direction_predicted
    ).mean()

    print("\nOverall Metrics")
    print("----------------")
    print(f"MAE:                  {mae:.6f}")
    print(f"RMSE:                 {rmse:.6f}")
    print(f"Pearson correlation:  {pearson:.6f}")
    print(f"Spearman correlation: {spearman:.6f}")
    print(
        f"Directional accuracy:{directional_accuracy:.6f}"
    )

    # Cross-sectional ranking evaluation.
    top1_returns = []
    top3_returns = []
    top5_returns = []
    average_returns = []

    for date, group in df.groupby("date"):
        group = group.sort_values(
            "predicted_return_5d",
            ascending=False
        )

        if len(group) >= 1:
            top1_returns.append(
                group.iloc[0][TARGET_COLUMN]
            )

        if len(group) >= 3:
            top3_returns.append(
                group.head(3)[TARGET_COLUMN].mean()
            )

        if len(group) >= 5:
            top5_returns.append(
                group.head(5)[TARGET_COLUMN].mean()
            )

        average_returns.append(
            group[TARGET_COLUMN].mean()
        )

    print("\nRanking Metrics")
    print("----------------")
    print(
        f"Top-1 average return:  "
        f"{np.mean(top1_returns):.6f}"
    )
    print(
        f"Top-3 average return:  "
        f"{np.mean(top3_returns):.6f}"
    )
    print(
        f"Top-5 average return:  "
        f"{np.mean(top5_returns):.6f}"
    )
    print(
        f"Universe average return:"
        f" {np.mean(average_returns):.6f}"
    )

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
