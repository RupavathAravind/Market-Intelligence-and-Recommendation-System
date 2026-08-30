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


def calculate_daily_spreads(df):
    daily_results = []

    for date, group in df.groupby("date"):

        group = group.dropna(
            subset=[
                "predicted_return",
                TARGET_COLUMN,
            ]
        )

        if len(group) < 6:
            continue

        group = group.sort_values(
            "predicted_return",
            ascending=False,
        )

        top3_return = (
            group.head(3)[TARGET_COLUMN].mean()
        )

        bottom3_return = (
            group.tail(3)[TARGET_COLUMN].mean()
        )

        spread = top3_return - bottom3_return

        daily_results.append(
            {
                "date": date,
                "top3_return": top3_return,
                "bottom3_return": bottom3_return,
                "spread": spread,
            }
        )

    return pd.DataFrame(daily_results)


def main():

    print("Running strategy robustness analysis...")

    df = load_validation_data()

    df = df.dropna(
        subset=FEATURE_COLUMNS + [TARGET_COLUMN]
    ).copy()

    print(f"Usable validation rows: {len(df)}")

    model = XGBRegressor()
    model.load_model(MODEL_PATH)

    df["predicted_return"] = model.predict(
        df[FEATURE_COLUMNS]
    )

    results = calculate_daily_spreads(df)

    print(f"Evaluation days: {len(results)}")

    spreads = results["spread"]

    mean_spread = spreads.mean()
    median_spread = spreads.median()
    std_spread = spreads.std()

    win_rate = (
        spreads > 0
    ).mean()

    # Remove the most extreme 5% of observations
    lower = spreads.quantile(0.05)
    upper = spreads.quantile(0.95)

    trimmed_spreads = spreads[
        (spreads >= lower) &
        (spreads <= upper)
    ]

    trimmed_mean = trimmed_spreads.mean()

    sharpe_like = (
        mean_spread / std_spread
        if std_spread != 0
        else np.nan
    )

    cumulative_spread = spreads.sum()

    print("\nRobustness Results")
    print("=" * 55)

    print(
        f"Mean daily spread:       "
        f"{mean_spread:.6f}"
    )

    print(
        f"Median daily spread:     "
        f"{median_spread:.6f}"
    )

    print(
        f"Spread standard deviation:"
        f" {std_spread:.6f}"
    )

    print(
        f"Spread win rate:          "
        f"{win_rate:.6f}"
    )

    print(
        f"5% trimmed mean spread:  "
        f"{trimmed_mean:.6f}"
    )

    print(
        f"Mean/std ratio:           "
        f"{sharpe_like:.6f}"
    )

    print(
        f"Cumulative spread:       "
        f"{cumulative_spread:.6f}"
    )

    print("\nSpread Percentiles")
    print("=" * 55)

    print(
        spreads.describe(
            percentiles=[
                0.05,
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
            ]
        )
    )

    print("\nRobustness analysis complete.")


if __name__ == "__main__":
    main()
