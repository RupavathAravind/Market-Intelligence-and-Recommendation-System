"""Tests for leakage-sensitive parts of the pipeline.

Run with:  python -m pytest -q
No database or network access is required (synthetic data only).
"""

import numpy as np
import pandas as pd
import pytest

from src.features.columns import CLEAN_FEATURE_COLUMNS, FEATURE_COLUMNS
from src.features.feature_engine import build_features
from src.research import backtest as bt
from src.research.labels import add_forward_returns
from src.research.walk_forward import WalkForwardConfig, run_walk_forward


TICKERS = ["SPY", "AAA", "BBB", "CCC", "DDD"]


def synthetic_prices(days=700, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=days)
    frames = []
    for i, ticker in enumerate(TICKERS):
        returns = rng.normal(0.0003 * i, 0.01 + 0.004 * i, size=days)
        close = 100 * np.exp(np.cumsum(returns))
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "date": dates,
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "adj_close": close,
                    "volume": rng.integers(1_000_000, 2_000_000, size=days).astype(float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices()


@pytest.fixture(scope="module")
def panel(prices):
    features = build_features(prices)
    return prices.merge(features, on=["ticker", "date"])


def test_feature_list_has_40_unique_columns():
    assert len(FEATURE_COLUMNS) == 40
    assert len(set(FEATURE_COLUMNS)) == 40
    assert set(CLEAN_FEATURE_COLUMNS) < set(FEATURE_COLUMNS)


def test_features_do_not_look_ahead(prices, panel):
    """Changing prices after a cutoff must not change features up to it."""
    cutoff = prices["date"].sort_values().unique()[500]

    shocked = prices.copy()
    future = shocked["date"] > cutoff
    shocked.loc[future, ["open", "high", "low", "close", "adj_close"]] *= 3.0
    shocked.loc[future, "volume"] *= 5.0

    original = build_features(prices)
    changed = build_features(shocked)

    columns = [c for c in FEATURE_COLUMNS if c != "drawdown"] + ["drawdown"]
    before = original[original["date"] <= cutoff].sort_values(["ticker", "date"])
    after = changed[changed["date"] <= cutoff].sort_values(["ticker", "date"])

    pd.testing.assert_frame_equal(
        before[columns].reset_index(drop=True),
        after[columns].reset_index(drop=True),
    )


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_forward_return_timing(prices, lag):
    horizon = 5
    labelled = add_forward_returns(prices, horizon=horizon, lag=lag)
    one = labelled[labelled["ticker"] == "AAA"].reset_index(drop=True)
    price = one["adj_close"]

    t = 100
    expected = price[t + lag + horizon] / price[t + lag] - 1
    assert one.loc[t, "fwd_return"] == pytest.approx(expected)

    # The last lag + horizon rows have no observable label.
    assert one["fwd_return"].tail(lag + horizon).isna().all()


@pytest.mark.parametrize("lag", [0, 1])
def test_walk_forward_training_labels_end_before_test_date(panel, monkeypatch, lag):
    """Every training label must be fully realised by the rebalance close."""
    import src.research.walk_forward as wf

    seen = []
    original_fit = wf._fit_ranker

    def spy_fit(train, features, params, relevance_bins=None):
        seen.append(train["pos"].max())
        return original_fit(train, features, params, relevance_bins)

    monkeypatch.setattr(wf, "_fit_ranker", spy_fit)

    labelled = add_forward_returns(panel, horizon=5, lag=lag)
    config = WalkForwardConfig(
        name="test",
        features=CLEAN_FEATURE_COLUMNS,
        universe=TICKERS,
        lag=lag,
        min_train_days=150,
        retrain_every=21,
        test_start="2015-01-01",
        model_params={**wf.DEFAULT_RANKER_PARAMS, "n_estimators": 10, "n_jobs": 1},
    )
    predictions, contributions = run_walk_forward(labelled, config, verbose=False)

    calendar = np.array(sorted(labelled.dropna(subset=CLEAN_FEATURE_COLUMNS)["date"].unique()))
    first_test_pos = int(np.searchsorted(calendar, predictions["date"].min()))

    assert seen, "model was never trained"
    # First training window ends exactly lag + horizon positions before test.
    assert seen[0] == first_test_pos - (lag + 5)
    assert len(predictions) == len(contributions)


def test_shap_contributions_sum_to_prediction(panel):
    import xgboost as xgb
    from src.research.walk_forward import DEFAULT_RANKER_PARAMS, _fit_ranker

    labelled = add_forward_returns(panel, 5, 1).dropna(
        subset=CLEAN_FEATURE_COLUMNS + ["fwd_return"]
    )
    model = _fit_ranker(
        labelled, CLEAN_FEATURE_COLUMNS,
        {**DEFAULT_RANKER_PARAMS, "n_estimators": 20, "n_jobs": 1},
    )
    x = labelled[CLEAN_FEATURE_COLUMNS].head(10)
    contrib = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
    np.testing.assert_allclose(contrib.sum(axis=1), model.predict(x), rtol=1e-4, atol=1e-4)


def test_performance_metrics_known_values():
    returns = pd.Series([0.10, -0.50, 0.20])
    p = bt.performance(returns, horizon=5)
    # Peak 1.10 -> trough 0.55 is a 50% drawdown.
    assert p["Max drawdown"] == pytest.approx(-0.5)
    assert p["Hit rate"] == pytest.approx(2 / 3)
    assert p["Cumulative return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)


def test_capm_recovers_beta_and_alpha():
    rng = np.random.default_rng(1)
    market = pd.Series(rng.normal(0.002, 0.02, 2000))
    strategy = 0.001 + 1.5 * market + pd.Series(rng.normal(0, 0.001, 2000))
    result = bt.capm(strategy, market, horizon=5)
    assert result["Beta"] == pytest.approx(1.5, abs=0.01)
    assert result["Alpha (ann.)"] == pytest.approx(0.001 * 252 / 5, rel=0.1)


def test_turnover_and_costs():
    predictions = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-08"] * 3),
            "ticker": ["A", "B", "C"] * 2,
            "score": [3, 2, 1, 1, 2, 3],
            "fwd_return": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "raw_volatility_60d": [0.01] * 6,
        }
    )
    result = bt.backtest_top_k(predictions, "score", top_k=1, cost_bps=10)
    # Period 1: buy A (turnover 1). Period 2: sell A, buy C (turnover 2).
    assert result["turnover"].tolist() == pytest.approx([1.0, 2.0])
    assert result["net_return"].tolist() == pytest.approx([-0.001, -0.002])


def test_relevance_buckets_are_equal_count_and_bounded():
    from src.research.walk_forward import make_relevance

    df = pd.DataFrame(
        {
            "date": ["d1"] * 100 + ["d2"] * 37,
            "fwd_return": np.r_[np.linspace(-1, 1, 100), np.linspace(-1, 1, 37)],
        }
    )
    labels = make_relevance(df, bins=10)
    assert labels.min() == 0 and labels.max() == 9
    assert (labels[:100].value_counts() == 10).all()
    # Higher return -> higher (or equal) bucket.
    assert labels[:100].is_monotonic_increasing
    assert labels[100:].is_monotonic_increasing
