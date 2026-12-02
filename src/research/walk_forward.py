"""Purged, expanding-window walk-forward evaluation for the XGBoost ranker.

At each rebalance date t (every ``horizon`` trading days):

1. Training set = every row whose label is fully observed by the close
   of t, i.e. signal dates s with  pos(s) + lag + horizon <= pos(t),
   minus an optional extra embargo. Purging is done on *trading-day
   positions*, not calendar days, so holidays cannot cause leakage.
2. The model is retrained every ``retrain_every`` trading days on that
   expanding window (no hyper-parameter tuning on test data).
3. All assets are scored at t. Scores, realised forward returns and
   per-feature SHAP contributions are stored for later analysis.

The output is a long frame of out-of-sample predictions that the
portfolio and metrics modules consume.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb

from src.research.labels import BASELINE_SIGNALS


DEFAULT_RANKER_PARAMS = {
    # Same configuration as scripts/walk_forward_backtest.py.
    "objective": "rank:ndcg",
    "eval_metric": "ndcg",
    "n_estimators": 300,
    "learning_rate": 0.03,
    "max_depth": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
}


@dataclass
class WalkForwardConfig:
    name: str
    features: list[str]
    universe: list[str]
    horizon: int = 5
    lag: int = 1
    retrain_every: int = 21
    min_train_days: int = 504
    embargo: int = 0
    test_start: str = "2015-01-01"
    cross_sectional_rank: bool = False
    # Training target: "raw" = forward return; "vol_adjusted" = forward
    # return / trailing 60-day volatility, so the model cannot score well
    # simply by ranking the riskiest assets first. Evaluation always uses
    # the raw forward return.
    target: str = "raw"
    # Universe name (config/universes.py) the panel was built from.
    universe_name: str = "core13"
    # None: relevance = within-date rank (fine for small universes).
    # k: relevance = within-date return bucket 0..k-1 (e.g. deciles).
    # XGBoost's NDCG gain only accepts labels <= 31, so large universes
    # must be bucketed.
    relevance_bins: int | None = None
    # Number of holdings in the evaluated top-k portfolio.
    top_k: int = 3
    model_params: dict = field(
        default_factory=lambda: dict(DEFAULT_RANKER_PARAMS)
    )


def cross_sectional_rank(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Replace each feature with its within-date percentile rank.

    Removes market-wide level shifts (e.g. every asset's volatility rising
    in a crisis) so the ranker only sees *relative* information, which is
    what a cross-sectional ranking problem needs.
    """
    result = df.copy()
    result[columns] = result.groupby("date")[columns].rank(pct=True)
    return result


def make_relevance(df: pd.DataFrame, bins: int | None = None) -> pd.Series:
    """Integer relevance label from the within-date rank of the target.

    bins=None -> rank 0..n-1; bins=k -> equal-count buckets 0..k-1.
    """
    column = "train_target" if "train_target" in df.columns else "fwd_return"
    grouped = df.groupby("date")[column]
    rank = grouped.rank(method="first", ascending=True) - 1

    if bins is None:
        return rank.astype(int)

    count = grouped.transform("count")
    return (rank * bins // count).astype(int)


def _fit_ranker(
    train: pd.DataFrame,
    features: list[str],
    params: dict,
    relevance_bins: int | None = None,
):
    train = train.sort_values(["date", "ticker"])
    qid = train["date"].factorize()[0]

    model = xgb.XGBRanker(**params)
    model.fit(
        train[features],
        make_relevance(train, relevance_bins),
        qid=qid,
        verbose=False,
    )
    return model


def run_walk_forward(
    panel: pd.DataFrame,
    config: WalkForwardConfig,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the walk-forward test.

    ``panel`` must already contain ``fwd_return`` (see labels.py) built
    with the same horizon and lag as ``config``.

    Returns
    -------
    predictions : one row per (rebalance date, ticker) with the model
                  score, realised forward return and baseline signals.
    contributions : SHAP-style per-feature contributions for the same rows.
    """
    features = list(config.features)

    df = panel[panel["ticker"].isin(config.universe)].copy()
    df = df.dropna(subset=features)

    # Keep the raw (untransformed) volatility for risk-based position sizing.
    df["raw_volatility_60d"] = df["volatility_60d"]

    if config.target == "vol_adjusted":
        df["train_target"] = df["fwd_return"] / df["raw_volatility_60d"]
    elif config.target == "raw":
        df["train_target"] = df["fwd_return"]
    else:
        raise ValueError(f"Unknown target: {config.target}")

    if config.cross_sectional_rank:
        df = cross_sectional_rank(df, features)

    calendar = np.array(sorted(df["date"].unique()))
    position = pd.Series(np.arange(len(calendar)), index=calendar)
    df["pos"] = df["date"].map(position)

    labelled = df.dropna(subset=["fwd_return"])
    last_labelled_pos = labelled["pos"].max()

    start_pos = int(np.searchsorted(calendar, np.datetime64(config.test_start)))
    start_pos = max(start_pos, config.min_train_days + config.lag + config.horizon)

    rebalance_positions = range(
        start_pos,
        int(last_labelled_pos) + 1,
        config.horizon,
    )

    gap = config.lag + config.horizon + config.embargo

    predictions = []
    contributions = []
    model = None
    last_train_pos = None

    for i, pos in enumerate(rebalance_positions):
        needs_training = (
            model is None
            or pos - last_train_pos >= config.retrain_every
        )

        if needs_training:
            train = labelled[labelled["pos"] <= pos - gap]
            model = _fit_ranker(
                train, features, config.model_params, config.relevance_bins
            )
            last_train_pos = pos

            if verbose:
                print(
                    f"  [{config.name}] retrain at "
                    f"{pd.Timestamp(calendar[pos]).date()} "
                    f"on {train['date'].nunique()} dates "
                    f"(last label date "
                    f"{pd.Timestamp(train['date'].max()).date()})"
                )

        test = labelled[labelled["pos"] == pos].copy()

        if len(test) < 2:
            continue

        test["score"] = model.predict(test[features])

        contrib = model.get_booster().predict(
            xgb.DMatrix(test[features]),
            pred_contribs=True,
        )
        contrib = pd.DataFrame(
            contrib[:, :-1],
            columns=features,
            index=test.index,
        )
        contrib.insert(0, "ticker", test["ticker"].values)
        contrib.insert(0, "date", test["date"].values)

        keep = [
            "date",
            "ticker",
            "score",
            "fwd_return",
            "raw_volatility_60d",
            *[c for c in ["sector"] if c in test.columns],
            *[c for c in BASELINE_SIGNALS.values() if c in test.columns],
        ]
        predictions.append(test[keep])
        contributions.append(contrib)

    predictions = pd.concat(predictions, ignore_index=True)
    contributions = pd.concat(contributions, ignore_index=True)

    return predictions, contributions
