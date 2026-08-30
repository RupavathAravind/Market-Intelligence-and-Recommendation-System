import numpy as np
import pandas as pd

from xgboost import XGBRanker

from src.database.connection import engine
from src.recommendation.model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


MODEL_PATH = "models/xgboost_ranker.json"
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

    print("Evaluating ranking model...")

    df = load_validation_data()

    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    ).copy()

    print(
        f"Usable validation rows: {len(df)}"
    )

    model = XGBRanker()
    model.load_model(MODEL_PATH)

    df["ranking_score"] = model.predict(
        df[FEATURE_COLUMNS]
    )

    daily_results = []

    for date, group in df.groupby("date"):

        group = group.sort_values(
            "ranking_score",
            ascending=False,
        )

        if len(group) < 6:
            continue

        top1_return = (
            group.iloc[0][TARGET_COLUMN]
        )

        top3_return = (
            group.head(3)[TARGET_COLUMN].mean()
        )

        top5_return = (
            group.head(5)[TARGET_COLUMN].mean()
        )

        bottom3_return = (
            group.tail(3)[TARGET_COLUMN].mean()
        )

        universe_return = (
            group[TARGET_COLUMN].mean()
        )

        daily_results.append(
            {
                "date": date,
                "top1": top1_return,
                "top3": top3_return,
                "top5": top5_return,
                "bottom3": bottom3_return,
                "universe": universe_return,
                "spread": (
                    top3_return - bottom3_return
                ),
                "top1_positive": (
                    top1_return > 0
                ),
                "top3_positive": (
                    top3_return > 0
                ),
            }
        )

    results = pd.DataFrame(
        daily_results
    )

    print(
        f"Evaluation days: {len(results)}"
    )

    print("\nRanking Model Results")
    print("=" * 55)

    print(
        f"Top-1 average return:      "
        f"{results['top1'].mean():.6f}"
    )

    print(
        f"Top-3 average return:      "
        f"{results['top3'].mean():.6f}"
    )

    print(
        f"Top-5 average return:      "
        f"{results['top5'].mean():.6f}"
    )

    print(
        f"Bottom-3 average return:   "
        f"{results['bottom3'].mean():.6f}"
    )

    print(
        f"Universe average return:   "
        f"{results['universe'].mean():.6f}"
    )

    print(
        f"Top-3 / Bottom-3 spread:   "
        f"{results['spread'].mean():.6f}"
    )

    print(
        f"Top-1 positive rate:        "
        f"{results['top1_positive'].mean():.6f}"
    )

    print(
        f"Top-3 positive rate:        "
        f"{results['top3_positive'].mean():.6f}"
    )

    print("\nSpread Statistics")
    print("=" * 55)

    print(
        results["spread"].describe()
    )

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
