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


def main():

    print("Running cross-sectional evaluation...")

    df = load_validation_data()

    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    ).copy()

    print(f"Usable validation rows: {len(df)}")

    # Load model
    model = XGBRegressor()
    model.load_model(MODEL_PATH)

    df["predicted_return"] = model.predict(
        df[FEATURE_COLUMNS]
    )

    daily_results = []

    for date, group in df.groupby("date"):

        group = group.sort_values(
            "predicted_return",
            ascending=False,
        )

        if len(group) < 6:
            continue

        top3 = group.head(3)
        bottom3 = group.tail(3)

        top3_return = top3[TARGET_COLUMN].mean()
        bottom3_return = bottom3[TARGET_COLUMN].mean()

        universe_return = group[TARGET_COLUMN].mean()

        spread = top3_return - bottom3_return

        top1_correct = (
            top3.iloc[0][TARGET_COLUMN]
            > 0
        )

        top3_correct = (
            top3[TARGET_COLUMN].mean()
            > 0
        )

        daily_results.append(
            {
                "date": date,
                "top3_return": top3_return,
                "bottom3_return": bottom3_return,
                "universe_return": universe_return,
                "spread": spread,
                "top1_positive": top1_correct,
                "top3_positive": top3_correct,
            }
        )

    results = pd.DataFrame(daily_results)

    print(f"Evaluation days: {len(results)}")

    print("\nCross-Sectional Results")
    print("=" * 50)

    print(
        f"Average Top-3 return:       "
        f"{results['top3_return'].mean():.6f}"
    )

    print(
        f"Average Bottom-3 return:    "
        f"{results['bottom3_return'].mean():.6f}"
    )

    print(
        f"Average Universe return:    "
        f"{results['universe_return'].mean():.6f}"
    )

    print(
        f"Average Long-Short spread:  "
        f"{results['spread'].mean():.6f}"
    )

    print(
        f"Top-1 positive rate:         "
        f"{results['top1_positive'].mean():.6f}"
    )

    print(
        f"Top-3 positive rate:         "
        f"{results['top3_positive'].mean():.6f}"
    )

    print("\nSpread Distribution")
    print("=" * 50)

    print(
        results["spread"].describe()
    )

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
