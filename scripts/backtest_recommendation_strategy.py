import numpy as np
import pandas as pd

from xgboost import XGBRanker

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS


MODEL_PATH = "models/xgboost_ranker.json"

BACKTEST_START = "2026-01-01"

INITIAL_CAPITAL = 1.0

TOP_K = 3

HOLDING_PERIOD = 5


def load_backtest_data():

    columns = ", ".join(
        [
            "ticker",
            "date",
            *FEATURE_COLUMNS,
            "target_return_5d",
        ]
    )

    query = f"""
        SELECT {columns}
        FROM recommendation_training_data
        WHERE date >= '{BACKTEST_START}'
        ORDER BY date, ticker
    """

    return pd.read_sql(query, engine)


def generate_predictions(df):

    model = XGBRanker()

    model.load_model(MODEL_PATH)

    df = df.dropna(
        subset=FEATURE_COLUMNS
    ).copy()

    df["ranking_score"] = model.predict(
        df[FEATURE_COLUMNS]
    )

    return df


def select_rebalance_dates(df):

    dates = sorted(
        df["date"].unique()
    )

    return dates[::HOLDING_PERIOD]


def build_strategy_returns(df):

    rebalance_dates = select_rebalance_dates(df)

    strategy_returns = []

    for date in rebalance_dates:

        day_data = df[
            df["date"] == date
        ].copy()

        if len(day_data) < TOP_K:
            continue

        ranked = day_data.sort_values(
            "ranking_score",
            ascending=False,
        )

        top_stocks = ranked.head(TOP_K)

        portfolio_return = (
            top_stocks["target_return_5d"]
            .mean()
        )

        universe_return = (
            day_data["target_return_5d"]
            .mean()
        )

        spy_rows = day_data[
            day_data["ticker"] == "SPY"
        ]

        if not spy_rows.empty:

            spy_return = spy_rows.iloc[0][
                "target_return_5d"
            ]

        else:

            spy_return = np.nan

        strategy_returns.append(
            {
                "date": date,
                "strategy_return": portfolio_return,
                "universe_return": universe_return,
                "spy_return": spy_return,
                "selected_stocks": ", ".join(
                    top_stocks["ticker"]
                ),
            }
        )

    return pd.DataFrame(
        strategy_returns
    )


def calculate_metrics(
    returns,
    name,
):

    returns = returns.dropna()

    cumulative_return = (
        (1 + returns).prod() - 1
    )

    average_return = returns.mean()

    volatility = returns.std()

    periods_per_year = (
        252 / HOLDING_PERIOD
    )

    annualized_return = (
        (1 + cumulative_return)
        ** (periods_per_year / len(returns))
        - 1
    )

    annualized_volatility = (
        volatility
        * np.sqrt(periods_per_year)
    )

    sharpe = (
        average_return / volatility
        * np.sqrt(periods_per_year)
        if volatility != 0
        else np.nan
    )

    cumulative_curve = (
        1 + returns
    ).cumprod()

    running_max = (
        cumulative_curve.cummax()
    )

    drawdown = (
        cumulative_curve / running_max
    ) - 1

    max_drawdown = drawdown.min()

    win_rate = (
        returns > 0
    ).mean()

    return {
        "Strategy": name,
        "Cumulative Return": cumulative_return,
        "Annualized Return": annualized_return,
        "Annualized Volatility": annualized_volatility,
        "Sharpe": sharpe,
        "Max Drawdown": max_drawdown,
        "Win Rate": win_rate,
    }


def main():

    print(
        "Running recommendation strategy backtest..."
    )

    df = load_backtest_data()

    print(
        f"Loaded {len(df)} validation rows."
    )

    df = generate_predictions(df)

    print(
        f"Usable rows: {len(df)}"
    )

    results = build_strategy_returns(
        df
    )

    print(
        f"Backtest periods: {len(results)}"
    )

    print("\nSelected Stocks")
    print("=" * 60)

    for _, row in results.iterrows():

        print(
            f"{row['date']}  "
            f"{row['selected_stocks']}"
        )

    strategy_metrics = calculate_metrics(
        results["strategy_return"],
        "Top-3 Strategy",
    )

    universe_metrics = calculate_metrics(
        results["universe_return"],
        "Equal-Weight Universe",
    )

    spy_metrics = calculate_metrics(
        results["spy_return"],
        "SPY",
    )

    metrics = pd.DataFrame(
        [
            strategy_metrics,
            universe_metrics,
            spy_metrics,
        ]
    )

    print("\nBacktest Results")
    print("=" * 90)

    print(
        metrics.to_string(
            index=False,
            formatters={
                "Cumulative Return":
                    "{:.2%}".format,
                "Annualized Return":
                    "{:.2%}".format,
                "Annualized Volatility":
                    "{:.2%}".format,
                "Sharpe":
                    "{:.3f}".format,
                "Max Drawdown":
                    "{:.2%}".format,
                "Win Rate":
                    "{:.2%}".format,
            },
        )
    )

    results.to_csv(
        "backtest_results.csv",
        index=False,
    )

    print(
        "\nDetailed results saved to "
        "backtest_results.csv"
    )

    print("\nBacktest complete.")


if __name__ == "__main__":
    main()
