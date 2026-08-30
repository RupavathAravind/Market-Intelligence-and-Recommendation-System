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

    n = len(selected)

    return np.full(
        n,
        1.0 / n,
    )


def score_weights(selected):

    scores = selected[
        "ranking_score"
    ].to_numpy()

    # Shift scores so that all weights are positive.
    scores = scores - scores.min()

    # Prevent zero total weight.
    scores = scores + 1e-6

    weights = scores / scores.sum()

    # Apply maximum position constraint.
    weights = np.minimum(
        weights,
        MAX_POSITION,
    )

    # Renormalize.
    weights = (
        weights / weights.sum()
    )

    return weights


def calculate_turnover(
    previous_weights,
    current_tickers,
    current_weights,
):

    current_map = dict(
        zip(
            current_tickers,
            current_weights,
        )
    )

    all_tickers = set(
        previous_weights
    ) | set(current_map)

    turnover = 0.0

    for ticker in all_tickers:

        old_weight = previous_weights.get(
            ticker,
            0.0,
        )

        new_weight = current_map.get(
            ticker,
            0.0,
        )

        turnover += abs(
            new_weight - old_weight
        )

    return turnover


def build_backtest(df):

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

        # Equal-weight portfolio
        ew = equal_weights(
            selected
        )

        selected["equal_weight"] = ew

        equal_return = np.sum(
            selected["equal_weight"]
            * selected["target_return_5d"]
        )

        # Score-weighted portfolio
        sw = score_weights(
            selected
        )

        selected["score_weight"] = sw

        score_return = np.sum(
            selected["score_weight"]
            * selected["target_return_5d"]
        )

        turnover = calculate_turnover(
            previous_weights,
            selected["ticker"].tolist(),
            selected["score_weight"].tolist(),
        )

        transaction_cost = (
            turnover
            * TRANSACTION_COST
        )

        score_return_after_cost = (
            score_return
            - transaction_cost
        )

        previous_weights = dict(
            zip(
                selected["ticker"],
                selected["score_weight"],
            )
        )

        universe_return = (
            day_data[
                "target_return_5d"
            ].mean()
        )

        spy_rows = day_data[
            day_data["ticker"] == "SPY"
        ]

        spy_return = (
            spy_rows.iloc[0][
                "target_return_5d"
            ]
            if not spy_rows.empty
            else np.nan
        )

        results.append(
            {
                "date": date,
                "equal_weight_return":
                    equal_return,
                "score_weighted_return":
                    score_return,
                "score_weighted_after_cost":
                    score_return_after_cost,
                "universe_return":
                    universe_return,
                "spy_return":
                    spy_return,
                "turnover":
                    turnover,
                "transaction_cost":
                    transaction_cost,
                "selected_stocks":
                    ", ".join(
                        selected["ticker"]
                    ),
            }
        )

    return pd.DataFrame(
        results
    )


def calculate_metrics(
    returns,
    name,
):

    returns = returns.dropna()

    cumulative_return = (
        (1 + returns).prod() - 1
    )

    average_return = (
        returns.mean()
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
        * np.sqrt(periods_per_year)
    )

    sharpe = (
        average_return
        / volatility
        * np.sqrt(periods_per_year)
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
        "Strategy": name,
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
    }


def main():

    print(
        "Running portfolio construction backtest..."
    )

    df = load_backtest_data()

    print(
        f"Loaded {len(df)} rows."
    )

    df = generate_predictions(df)

    results = build_backtest(
        df
    )

    print(
        f"Backtest periods: "
        f"{len(results)}"
    )

    print("\nAverage Turnover")
    print("=" * 50)

    print(
        f"{results['turnover'].mean():.4f}"
    )

    print("\nTotal Transaction Costs")
    print("=" * 50)

    print(
        f"{results['transaction_cost'].sum():.6f}"
    )

    metrics = pd.DataFrame(
        [
            calculate_metrics(
                results[
                    "equal_weight_return"
                ],
                "Equal-Weight Top-3",
            ),
            calculate_metrics(
                results[
                    "score_weighted_return"
                ],
                "Score-Weighted Top-3",
            ),
            calculate_metrics(
                results[
                    "score_weighted_after_cost"
                ],
                "Score-Weighted After Costs",
            ),
            calculate_metrics(
                results[
                    "universe_return"
                ],
                "Equal-Weight Universe",
            ),
            calculate_metrics(
                results[
                    "spy_return"
                ],
                "SPY",
            ),
        ]
    )

    print("\nPortfolio Construction Results")
    print("=" * 100)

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
        "portfolio_backtest_results.csv",
        index=False,
    )

    print(
        "\nResults saved to "
        "portfolio_backtest_results.csv"
    )

    print(
        "\nPortfolio construction "
        "backtest complete."
    )


if __name__ == "__main__":
    main()
