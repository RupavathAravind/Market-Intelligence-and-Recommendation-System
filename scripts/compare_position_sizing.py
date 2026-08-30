import numpy as np
import pandas as pd

from xgboost import XGBRanker

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS


MODEL_PATH = "models/xgboost_ranker.json"

BACKTEST_START = "2026-01-01"

TOP_K = 3

HOLDING_PERIOD = 5

TRANSACTION_COST = 0.0002

MAX_POSITION = 0.60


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


def equal_weights(selected):

    return np.full(
        len(selected),
        1.0 / len(selected),
    )


def rank_weights(selected):

    # Rank 1 gets weight 3,
    # rank 2 gets weight 2,
    # rank 3 gets weight 1.

    raw = np.arange(
        len(selected),
        0,
        -1,
        dtype=float,
    )

    weights = raw / raw.sum()

    weights = np.minimum(
        weights,
        MAX_POSITION,
    )

    return weights / weights.sum()


def score_weights(selected):

    scores = selected[
        "ranking_score"
    ].to_numpy()

    scores = scores - scores.min()

    scores = scores + 1e-6

    weights = (
        scores / scores.sum()
    )

    weights = np.minimum(
        weights,
        MAX_POSITION,
    )

    return weights / weights.sum()


def calculate_turnover(
    previous_weights,
    tickers,
    weights,
):

    current_weights = dict(
        zip(
            tickers,
            weights,
        )
    )

    all_tickers = (
        set(previous_weights)
        | set(current_weights)
    )

    turnover = 0.0

    for ticker in all_tickers:

        old_weight = (
            previous_weights.get(
                ticker,
                0.0,
            )
        )

        new_weight = (
            current_weights.get(
                ticker,
                0.0,
            )
        )

        turnover += abs(
            new_weight - old_weight
        )

    return turnover


def run_strategy(
    df,
    weighting_function,
    strategy_name,
):

    rebalance_dates = (
        select_rebalance_dates(df)
    )

    results = []

    previous_weights = {}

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

        selected = ranked.head(
            TOP_K
        ).copy()

        weights = weighting_function(
            selected
        )

        portfolio_return = np.sum(
            weights
            * selected[
                "target_return_5d"
            ].to_numpy()
        )

        turnover = calculate_turnover(
            previous_weights,
            selected[
                "ticker"
            ].tolist(),
            weights,
        )

        cost = (
            turnover
            * TRANSACTION_COST
        )

        net_return = (
            portfolio_return - cost
        )

        previous_weights = dict(
            zip(
                selected["ticker"],
                weights,
            )
        )

        results.append(
            {
                "date": date,
                "strategy": strategy_name,
                "gross_return":
                    portfolio_return,
                "net_return":
                    net_return,
                "turnover":
                    turnover,
                "transaction_cost":
                    cost,
                "selected":
                    ", ".join(
                        selected["ticker"]
                    ),
            }
        )

    return pd.DataFrame(results)


def calculate_metrics(
    results,
):

    returns = results[
        "net_return"
    ].dropna()

    cumulative_return = (
        (1 + returns).prod() - 1
    )

    volatility = (
        returns.std()
    )

    periods_per_year = (
        252 / HOLDING_PERIOD
    )

    annualized_return = (
        (1 + cumulative_return)
        ** (
            periods_per_year
            / len(returns)
        )
        - 1
    )

    annualized_volatility = (
        volatility
        * np.sqrt(
            periods_per_year
        )
    )

    sharpe = (
        returns.mean()
        / volatility
        * np.sqrt(
            periods_per_year
        )
        if volatility != 0
        else np.nan
    )

    curve = (
        1 + returns
    ).cumprod()

    running_max = (
        curve.cummax()
    )

    drawdown = (
        curve / running_max
    ) - 1

    max_drawdown = (
        drawdown.min()
    )

    win_rate = (
        returns > 0
    ).mean()

    return {
        "Cumulative Return":
            cumulative_return,
        "Annualized Return":
            annualized_return,
        "Annualized Volatility":
            annualized_volatility,
        "Sharpe":
            sharpe,
        "Max Drawdown":
            max_drawdown,
        "Win Rate":
            win_rate,
        "Average Turnover":
            results[
                "turnover"
            ].mean(),
        "Total Costs":
            results[
                "transaction_cost"
            ].sum(),
    }


def main():

    print(
        "Comparing position sizing strategies..."
    )

    df = load_backtest_data()

    df = generate_predictions(df)

    strategies = [
        (
            "Equal Weight",
            equal_weights,
        ),
        (
            "Rank Weight",
            rank_weights,
        ),
        (
            "Score Weight",
            score_weights,
        ),
    ]

    all_results = []

    for name, function in strategies:

        result = run_strategy(
            df,
            function,
            name,
        )

        all_results.append(
            result
        )

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    metrics = []

    for name in combined[
        "strategy"
    ].unique():

        strategy_data = combined[
            combined["strategy"] == name
        ]

        result = calculate_metrics(
            strategy_data
        )

        result[
            "Strategy"
        ] = name

        metrics.append(result)

    metrics_df = pd.DataFrame(
        metrics
    )

    columns = [
        "Strategy",
        "Cumulative Return",
        "Annualized Return",
        "Annualized Volatility",
        "Sharpe",
        "Max Drawdown",
        "Win Rate",
        "Average Turnover",
        "Total Costs",
    ]

    metrics_df = metrics_df[
        columns
    ]

    print("\nPosition Sizing Comparison")
    print("=" * 110)

    print(
        metrics_df.to_string(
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
                "Average Turnover":
                    "{:.3f}".format,
                "Total Costs":
                    "{:.4f}".format,
            },
        )
    )

    combined.to_csv(
        "position_sizing_results.csv",
        index=False,
    )

    print(
        "\nDetailed results saved to "
        "position_sizing_results.csv"
    )

    print(
        "\nPosition sizing comparison complete."
    )


if __name__ == "__main__":
    main()
