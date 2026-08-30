import numpy as np
import pandas as pd

from xgboost import XGBRanker

from src.database.connection import engine
from src.recommendation.model import FEATURE_COLUMNS


TOP_K = 3
HOLDING_PERIOD = 5

TRAIN_START = "2021-01-01"
BACKTEST_START = "2024-01-01"

TRANSACTION_COST = 0.0002
MAX_POSITION = 0.60


def load_data():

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
        WHERE date >= '{TRAIN_START}'
        ORDER BY date, ticker
    """

    return pd.read_sql(query, engine)


def prepare_data(df):

    df = df.dropna(
        subset=FEATURE_COLUMNS + [
            "target_return_5d"
        ]
    ).copy()

    df["date"] = pd.to_datetime(
        df["date"]
    )

    return df


def create_relevance(df):

    df = df.copy()

    df["relevance"] = (
        df.groupby("date")[
            "target_return_5d"
        ]
        .rank(
            method="average",
            ascending=True,
        )
    )

    return df


def get_rebalance_dates(df):

    dates = sorted(
        df.loc[
            df["date"]
            >= pd.Timestamp(BACKTEST_START),
            "date",
        ].unique()
    )

    return dates[::HOLDING_PERIOD]


def train_model(train_df):

    model = XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg",
        n_estimators=300,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    X = train_df[
        FEATURE_COLUMNS
    ]

    y = train_df[
        "relevance"
    ]

    qid = (
        train_df["date"]
        .astype(str)
        .factorize()[0]
    )

    model.fit(
        X,
        y,
        qid=qid,
        verbose=False,
    )

    return model


def equal_weights(selected):

    return np.full(
        len(selected),
        1.0 / len(selected),
    )


def rank_weights(selected):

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

    scores = (
        scores - scores.min()
    )

    scores += 1e-6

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


def run_walk_forward(df):

    rebalance_dates = (
        get_rebalance_dates(df)
    )

    results = []

    previous_weights = {}

    for i, date in enumerate(
        rebalance_dates
    ):

        print(
            f"[{i + 1}/"
            f"{len(rebalance_dates)}] "
            f"Processing {date.date()}"
        )

        purge_cutoff = (
             date
             - pd.Timedelta(days=7)
        )

        train_df = df[
            df["date"] < purge_cutoff
        ].copy()

        test_df = df[
            df["date"] == date
        ].copy()

        if len(test_df) < TOP_K:
            continue

        if train_df["date"].nunique() < 100:
            continue

        train_df = create_relevance(
            train_df
        )

        model = train_model(
            train_df
        )

        test_df["ranking_score"] = (
            model.predict(
                test_df[
                    FEATURE_COLUMNS
                ]
            )
        )

        ranked = test_df.sort_values(
            "ranking_score",
            ascending=False,
        )

        selected = ranked.head(
            TOP_K
        ).copy()

        ew = equal_weights(
            selected
        )

        rw = rank_weights(
            selected
        )

        sw = score_weights(
            selected
        )

        equal_return = np.sum(
            ew
            * selected[
                "target_return_5d"
            ].to_numpy()
        )

        rank_return = np.sum(
            rw
            * selected[
                "target_return_5d"
            ].to_numpy()
        )

        score_return = np.sum(
            sw
            * selected[
                "target_return_5d"
            ].to_numpy()
        )

        turnover = calculate_turnover(
            previous_weights,
            selected[
                "ticker"
            ].tolist(),
            sw,
        )

        transaction_cost = (
            turnover
            * TRANSACTION_COST
        )

        score_net_return = (
            score_return
            - transaction_cost
        )

        previous_weights = dict(
            zip(
                selected["ticker"],
                sw,
            )
        )

        universe_return = (
            test_df[
                "target_return_5d"
            ].mean()
        )

        spy_rows = test_df[
            test_df["ticker"] == "SPY"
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
                "equal_return":
                    equal_return,
                "rank_return":
                    rank_return,
                "score_return":
                    score_return,
                "score_net_return":
                    score_net_return,
                "universe_return":
                    universe_return,
                "spy_return":
                    spy_return,
                "turnover":
                    turnover,
                "transaction_cost":
                    transaction_cost,
                "selected":
                    ", ".join(
                        selected[
                            "ticker"
                        ]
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

    if len(returns) == 0:
        return {
            "Strategy": name
        }

    cumulative = (
        (1 + returns).prod() - 1
    )

    volatility = returns.std()

    periods_per_year = (
        252 / HOLDING_PERIOD
    )

    annualized_return = (
        (1 + cumulative)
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
        if volatility > 0
        else np.nan
    )

    curve = (
        1 + returns
    ).cumprod()

    drawdown = (
        curve
        / curve.cummax()
        - 1
    )

    return {
        "Strategy": name,
        "Cumulative Return":
            cumulative,
        "Annualized Return":
            annualized_return,
        "Annualized Volatility":
            annualized_volatility,
        "Sharpe":
            sharpe,
        "Max Drawdown":
            drawdown.min(),
        "Win Rate":
            (returns > 0).mean(),
    }


def main():

    print(
        "Running walk-forward backtest..."
    )

    df = load_data()

    print(
        f"Raw rows loaded: {len(df)}"
    )

    df = prepare_data(df)

    print(
        f"Usable rows: {len(df)}"
    )

    results = run_walk_forward(
        df
    )

    print(
        f"\nCompleted periods: "
        f"{len(results)}"
    )

    metrics = pd.DataFrame(
        [
            calculate_metrics(
                results["equal_return"],
                "Equal-Weight Top-3",
            ),
            calculate_metrics(
                results["rank_return"],
                "Rank-Weighted Top-3",
            ),
            calculate_metrics(
                results["score_net_return"],
                "Score-Weighted After Costs",
            ),
            calculate_metrics(
                results["universe_return"],
                "Equal-Weight Universe",
            ),
            calculate_metrics(
                results["spy_return"],
                "SPY",
            ),
        ]
    )

    print(
        "\nWalk-Forward Results"
    )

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
        "walk_forward_results.csv",
        index=False,
    )

    print(
        "\nResults saved to "
        "walk_forward_results.csv"
    )

    print(
        "\nWalk-forward backtest complete."
    )


if __name__ == "__main__":
    main()
