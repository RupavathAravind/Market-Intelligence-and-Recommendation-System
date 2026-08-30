import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from src.database.connection import engine
from src.recommendation.model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


MODEL_PATH = "models/xgboost_5d_return.json"
VALIDATION_START = "2026-01-01"


def load_validation_data():
    columns = ", ".join(
        [
            "ticker",
            "date",
            *FEATURE_COLUMNS,
            TARGET_COLUMN,
        ]
    )

    query = f"""
        SELECT {columns}
        FROM recommendation_training_data
        WHERE date >= '{VALIDATION_START}'
        ORDER BY date, ticker
    """

    return pd.read_sql(query, engine)


def evaluate_strategy(df, prediction_column):
    top1 = []
    top3 = []
    top5 = []
    actual = []
    predicted = []

    for date, group in df.groupby("date"):

        group = group.dropna(
            subset=[prediction_column, TARGET_COLUMN]
        )

        if group.empty:
            continue

        group = group.sort_values(
            prediction_column,
            ascending=False,
        )

        top1.append(
            group.iloc[0][TARGET_COLUMN]
        )

        if len(group) >= 3:
            top3.append(
                group.head(3)[TARGET_COLUMN].mean()
            )

        if len(group) >= 5:
            top5.append(
                group.head(5)[TARGET_COLUMN].mean()
            )

        actual.extend(
            group[TARGET_COLUMN].tolist()
        )

        predicted.extend(
            group[prediction_column].tolist()
        )

    return {
        "top1": np.mean(top1),
        "top3": np.mean(top3),
        "top5": np.mean(top5),
        "spearman": pd.Series(predicted).corr(
            pd.Series(actual),
            method="spearman",
        ),
    }


def main():
    print("Comparing recommendation strategies...")

    df = load_validation_data()

    print(f"Validation rows loaded: {len(df)}")

    df = df.dropna(
        subset=[
            "return_5d",
            "momentum_20d",
            "relative_return_spy_20",
            TARGET_COLUMN,
        ]
    ).copy()

    # -------------------------------------------------
    # XGBoost
    # -------------------------------------------------

    model = XGBRegressor()
    model.load_model(MODEL_PATH)

    df["xgboost"] = model.predict(
        df[FEATURE_COLUMNS]
    )

    # -------------------------------------------------
    # Baselines
    # -------------------------------------------------

    df["5d_return"] = df["return_5d"]

    df["20d_momentum"] = df["momentum_20d"]

    df["relative_strength"] = (
        df["relative_return_spy_20"]
    )

    strategies = {
        "XGBoost": "xgboost",
        "5D Return": "5d_return",
        "20D Momentum": "20d_momentum",
        "Relative SPY": "relative_strength",
    }

    print("\nResults")
    print("=" * 70)

    results = []

    for name, column in strategies.items():

        metrics = evaluate_strategy(
            df,
            column,
        )

        results.append(
            {
                "Strategy": name,
                "Top-1": metrics["top1"],
                "Top-3": metrics["top3"],
                "Top-5": metrics["top5"],
                "Spearman": metrics["spearman"],
            }
        )

    results_df = pd.DataFrame(results)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\nComparison complete.")


if __name__ == "__main__":
    main()
