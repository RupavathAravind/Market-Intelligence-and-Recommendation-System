# Market Intelligence & Explainable ML Recommendation System

A quantitative research and recommendation system for US equities and ETFs
(13 assets in production, 102 large caps in research). It ingests daily market data into PostgreSQL, engineers 40
features, trains an **XGBoost learning-to-rank model** to rank assets by expected
5-day return, serves ranked BUY/HOLD/AVOID recommendations with **per-prediction
SHAP explanations** through a FastAPI service and Streamlit dashboard, and
evaluates the model with a **purged walk-forward backtest** against market and
rule-based baselines.

The emphasis is on *whether the model is actually useful*, not only on building
it. The research was done in two deliberate phases:

| Phase | Universe | Purpose |
|---|---|---|
| **1. Build & diagnose** | 13 hand-picked assets | Small enough to inspect every holding by eye. Used to build the pipeline and evaluation harness and to find failure modes quickly. |
| **2. Scale & validate** | ~100 large-cap US stocks with sectors | Test whether the phase-1 findings hold on a broader, less biased universe, with statistics that can be trusted. Add sector analysis. |

Headline findings (details in
[What we learned](#what-we-learned-research-log)):

> **Phase 1 (13 assets).** Over 2015–2026 out-of-sample (≈600 weekly
> periods), the model's top-3 portfolio returned 36–44% a year, but with a
> beta of ~1.55 to SPY and a lower Sharpe ratio than simply holding all 13
> assets. Its scores correlate +0.7 with a plain "buy the most volatile
> assets" rule that does as well or better, and its rank IC against
> volatility-adjusted returns is ≈ 0. Removing price-level features improved
> every metric.
>
> **Phase 2 (102 large caps).** The finding held at scale. The model's
> top-10 portfolio returned 33% a year, beat 93% of random portfolios and the
> equal-weight universe in 10 of 12 years. But beta was 1.63, its ranking
> still correlated +0.69 with volatility, and its volatility-adjusted IC was
> −0.005 (t = −0.7). Even within sectors it picked stocks no better than the
> volatility rule. Training on a volatility-adjusted target turned it into a
> defensive low-volatility portfolio (Sharpe 1.07, drawdown −20%), with no
> significant selection skill and an advantage that disappears at 10 bps
> costs.
>
> **Conclusion:** the model is a **volatility/beta tilt, not a stock
> selector**. Survivorship bias in a current constituent list flatters
> exactly that tilt.

---

## Contents

- [System overview](#system-overview)
- [Data and universe](#data-and-universe)
- [Features](#features)
- [Model](#model)
- [Evaluation methodology](#evaluation-methodology)
- [Design decisions and rationale](#design-decisions-and-rationale)
- [Results](#results)
- [What we learned (research log)](#what-we-learned-research-log)
- [Explainability](#explainability)
- [API and dashboard](#api-and-dashboard)
- [How to run](#how-to-run)
- [Repository layout](#repository-layout)
- [Key concepts (glossary)](#key-concepts-glossary)
- [Limitations](#limitations)
- [Future work: what more could be done, and why](#future-work-what-more-could-be-done-and-why)

---

## System overview

```mermaid
flowchart LR
    A[yfinance] --> B[(market_data)]
    B --> C[Feature engine<br/>40 features]
    C --> D[(market_features)]
    D --> E[(recommendation_training_data<br/>+ 5-day forward return)]
    E --> F[XGBoost ranker<br/>rank:ndcg]
    F --> G[(recommendations)]
    G --> H[FastAPI]
    H --> I[Streamlit dashboard]
    C --> R[Research harness<br/>purged walk-forward]
    R --> S[reports/ + figures]
```

| Layer | Implementation |
|---|---|
| Storage | PostgreSQL 16 (`assets`, `market_data`, `market_features`, `recommendation_training_data`, `recommendations`) |
| Ingestion | `src/ingestion/` – yfinance download, OHLC / duplicate validation, idempotent upserts |
| Features | `src/features/` – 8 modules, one per feature family |
| Models | `src/recommendation/` – `XGBRanker` (production) and `XGBRegressor` (5-day return) |
| Research | `src/research/` – walk-forward engine, labels, backtester, metrics |
| Serving | `src/api/` (FastAPI), `app.py` (Streamlit) |

## Data and universe

**Phase 1 – 13 instruments** (`config/assets.py`, also used by the PostgreSQL
pipeline and API):

| Group | Tickers |
|---|---|
| Technology / growth | AAPL, MSFT, NVDA, AMZN, TSLA |
| Financials, energy, healthcare, staples | JPM, XOM, JNJ, KO, PG |
| ETFs (market, gold, long bonds) | SPY, GLD, TLT |

This list was chosen to be quick to build and debug on, and it was chosen with
hindsight: it includes the decade's biggest winners (NVDA, TSLA). That is
acceptable for building the system, but it means phase-1 *performance* numbers
cannot be taken at face value. Phase 2 exists to address this.

**Phase 2 – 102 large-cap US stocks** (`config/universes.py`, approximately
the S&P 100, one share class per company), each tagged with its GICS sector:
Financials 18, Information Technology 17, Health Care 15, Industrials 14,
Consumer Discretionary 10, Consumer Staples 10, Communication Services 9,
Energy 3, Utilities 3, Real Estate 2, Materials 1. Stocks that listed after
2010 (e.g. ABBV, PYPL, UBER, PLTR) enter once they have a year of history, so
each date has 93–102 stocks. SPY is downloaded as the market reference for the
beta and relative-return features. This is still a *current* constituent list,
so some survivorship bias remains (companies that left the index are missing),
but it is far broader and less hand-picked than phase 1.

The production pipeline stores 5 years in PostgreSQL. The research harness
downloads 2010–2026 directly so that the walk-forward test covers
**2015-01 → 2026-11 (≈600 weekly periods)**, including the 2018 sell-off,
the 2020 crash, and the 2022 bear market.

## Features

40 features, all computed from information available at the close of day *t*
(verified by a test that perturbs future prices and checks no past feature
changes – `tests/test_research.py::test_features_do_not_look_ahead`).

| Family | Features |
|---|---|
| Returns | `return_1d/5d/20d/60d/252d` |
| Volatility | `volatility_5d/20d/60d/252d`, `annualized_volatility_*` |
| Trend | `sma_20/50/200`, `price_vs_sma20/50/200`, `sma20_vs_sma50`, `sma50_vs_sma200` |
| Risk-adjusted momentum | `momentum_20d/60d/252d` (return ÷ scaled volatility) |
| Volume | `volume_change_1d`, `volume_sma_20`, `volume_ratio_20`, `volume_zscore_20` |
| Drawdown | `drawdown`, `max_drawdown_60d/252d` |
| Market linkage | `correlation_spy_20/60`, `beta_spy_20/60/252` |
| Relative strength | `relative_return_spy_5/20/60/252` |

**Clean feature set (31 features).** The research showed that 9 of the 40
features are problematic for a cross-sectional model, so a cleaned set is
defined in `src/features/columns.py`:

| Removed | Reason |
|---|---|
| `sma_20`, `sma_50`, `sma_200`, `volume_sma_20` | Raw price/volume *levels*: non-stationary and different by orders of magnitude between tickers, so trees use them as ticker identifiers. Adjusted-close levels also change retroactively after dividends. |
| `annualized_volatility_*` (4) | Exact copies of `volatility_*` × √252. |
| `drawdown` | Measured from the peak since the dataset starts, so it depends on the download start date. |

The clean variants also convert every feature to a **within-date percentile
rank**, so the model sees only *relative* information (e.g. "most volatile
asset today"), not market-wide level shifts.

## Model

- **Task:** learning-to-rank. Each trading day is a query group (13 assets in phase 1, 93–102 stocks in phase 2).
- **Label:** within-date rank of the 5-day forward return (phase 1), or its within-date decile 0–9 (phase 2, because XGBoost's NDCG objective accepts labels only up to 31). Higher = better.
- **Model:** `XGBRanker(objective="rank:ndcg", n_estimators=300–500, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8)`.
- **Recommendation mapping:** rank 1–2 → STRONG_BUY, 3–5 → BUY, 6–10 → HOLD,
  11–13 → AVOID. "Confidence" is the rank percentile, not a calibrated
  probability.

A regression variant (`XGBRegressor` on raw 5-day return) is kept for
comparison (`src/recommendation/model.py`).

## Evaluation methodology

Implemented in `src/research/` and run by `scripts/run_walk_forward_research.py`.

| Concern | How it is handled |
|---|---|
| **Look-ahead in features** | Rolling/backward-only windows; unit-tested by perturbing future prices. |
| **Execution timing** | Signal at close *t*; trade at close *t+1* (`lag=1`); hold 5 trading days. The original pipeline traded at close *t* (`lag=0`) – both are reported. |
| **Label leakage** | Training rows are purged by **trading-day position**: a row is used only if its label end (`t + lag + 5`) is on or before the rebalance date. Unit-tested. (The earlier script purged 7 *calendar* days, which is too short across holidays.) |
| **Time-based validation** | Expanding-window walk-forward from 2015, retraining every 21 trading days (63 in phase 2), no hyper-parameter tuning on test data. |
| **Overlapping returns** | Rebalance every 5 days with 5-day holds → non-overlapping periods, so t-stats and Sharpe ratios are not inflated. |
| **Transaction costs** | 5 bps per unit of traded notional; turnover measured against *drifted* weights. Sensitivity 0–50 bps. |
| **Ranking quality** | Rank IC (per-date Spearman of score vs realised return), IC t-stat, top-k minus bottom-k spread (k = 3 in phase 1, 10 in phase 2). |
| **Portfolio quality** | Annual return, volatility, Sharpe, Sortino, max drawdown, hit rate, turnover. |
| **Benchmark-relative** | Active return / information ratio vs the equal-weight universe; CAPM beta and alpha (with t-stat) vs SPY. |
| **Baselines** | 12-1 momentum, 1-month reversal, low volatility, high volatility, 60-day relative strength, equal-weight universe, SPY. |
| **Luck** | Model Sharpe ranked within 1,000 random top-k portfolios drawn from the same universe. |
| **Skill net of volatility** | Rank IC against volatility-adjusted forward returns (return ÷ trailing 60-day volatility), and the average cross-sectional correlation between the model score and each simple signal. |
| **Sectors (phase 2)** | IC split into within-sector and between-sector parts; sector-neutral portfolio; sector over/underweights. |
| **Stability** | Results by calendar year and by market regime (SPY above/below 200-day SMA; high/low volatility vs the expanding median – both known at the signal date). |

## Design decisions and rationale

Every choice below trades something off. The reasoning is recorded so it can be
challenged.

| Decision | Why | Trade-off / what would change it |
|---|---|---|
| **Learning-to-rank instead of regression** | A portfolio only needs the *order* of assets on each date, not exact return forecasts. Ranking within a date also removes the market-wide move, which a regression on raw returns mostly ends up predicting, and which no stock-selection model can control. | A ranker gives no return magnitude, so position sizing cannot use expected returns. The regression variant is kept for comparison. |
| **5-day horizon, weekly rebalance** | It matches the original project goal (short-term recommendations), and with 5-day holds it gives ~600 non-overlapping test periods, enough for meaningful t-stats. | Weekly price signals are weak and costly to trade (entries 8 and 13). A 21-day horizon is the main alternative (future work 4). |
| **Execution at the next close (t+1)** | Features use the closing price of day *t*, so trading at that same close is not achievable in practice. The original same-close assumption added ~3 points a year (entry 3). | Next-day open would be even more conservative; adjusted open prices are not stored. |
| **Purging by trading-day position** | A training label is only "known" once its 5-day window has ended. Counting trading days, not calendar days, makes the gap exact across weekends and holidays. Unit-tested. | Purging only covers label overlap; features are separately tested for look-ahead. |
| **Expanding window, periodic retraining, no hyper-parameter tuning** | Using all past data at each step mimics how the model would be used live. Tuning parameters on the test period would leak information and inflate results, so the original parameters were kept fixed. | The model may be under- or over-fitted; nested walk-forward tuning is future work 6. |
| **Cross-sectional percentile ranks of features** | The model should compare assets *on the same date*. Raw levels shift with the market regime (e.g. all volatilities rise in a crisis), which a tree would otherwise learn as noise. | Absolute information (e.g. "volatility is extreme today") is lost; that is a regime question, handled separately. |
| **Removing price-level features** | Raw prices act as ticker identifiers and change retroactively with dividend adjustments (entry 4). | 9 features dropped. Every metric improved, so nothing useful was lost. |
| **Decile labels in phase 2** | NDCG's gain function only accepts labels ≤ 31; deciles are also less noisy than an exact 1–100 rank of weekly returns. | Coarser label, losing ordering inside each decile. |
| **Equal-weight top-k portfolio** | Simplest construction, so results reflect the *ranking* and not the sizing scheme. Inverse-volatility and sector-neutral variants are reported alongside. | Not risk-optimised; a beta-neutral long-short book is future work 2. |
| **5 bps per unit traded, with sensitivity up to 50 bps** | A reasonable all-in cost for liquid large caps at small size. The sensitivity table shows where conclusions break. | Too low for small caps or large size; future work 3 replaces it with a size-based model. |
| **Equal-weight universe as the main benchmark (not SPY)** | The model can only pick from its universe. If the universe itself beats SPY (it does, alpha t = 5.1 in phase 1), beating SPY says nothing about the model (entry 9). | Both are reported. |
| **Rule-based baselines and random portfolios** | An ML model is only worth its complexity if it beats simple, transparent rules, and luck must be ruled out. The volatility rule turned out to be the key comparison. | Random portfolios do not control for beta (future work 9). |
| **Volatility-adjusted IC** | Raw IC rewards a model for ranking risky assets first in a rising market. Dividing returns by volatility asks whether the ranking is right *per unit of risk*, which separated a real signal from a volatility bet. | It controls for volatility, not for other factors such as momentum or sector. |
| **Two phases: 13 assets, then 102** | A small universe is fast to run and every holding can be inspected by eye, which is how the NVDA/TSLA concentration and price-level problems were found. The larger universe then tests whether the findings generalise. | Phase-1 performance is biased by hindsight, so it is used for diagnosis, not as the final result. |

## Results

All numbers are out-of-sample, weekly rebalanced, equal-weight top-k (top-3
in phase 1, top-10 in phase 2), net of 5 bps costs, 2015-01 → 2026-11.

### Phase 1 – 13 assets

**Model variants** (`reports/experiment_summary.csv`):

| Experiment | Universe | Features | Fill | Training target | Annual return | Sharpe | Max DD | Beta | Rank IC (t) | IC vs vol-adj. return (t) | Corr. with high-vol rule | Years > EW universe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `production_replica` | 13 | 40 | t+0 | raw return | 39% | 1.12 | −39% | 1.55 | 0.032 (2.2) | 0.003 (0.2) | 0.67 | 7/12 |
| `production_t1` | 13 | 40 | t+1 | raw return | 36% | 1.05 | −38% | 1.54 | 0.029 (2.1) | −0.009 (−0.7) | 0.67 | 7/12 |
| `clean_cs` | 13 | 31 | t+1 | raw return | 41% | 1.14 | −50% | 1.57 | 0.040 (2.8) | −0.002 (−0.1) | 0.72 | 9/12 |
| `clean_cs_stocks` | 10 | 31 | t+1 | raw return | 44% | 1.19 | −52% | 1.58 | 0.043 (2.5) | 0.013 (0.8) | 0.72 | 8/12 |
| `clean_cs_voladj` | 13 | 31 | t+1 | return ÷ volatility | 20% | 1.02 | −28% | 0.67 | −0.020 (−1.6) | −0.026 (−2.1) | −0.05 | 6/12 |
| `clean_cs_stocks_voladj` | 10 | 31 | t+1 | return ÷ volatility | 29% | 1.14 | −38% | 1.09 | 0.000 (0.0) | 0.003 (0.2) | −0.08 | 7/12 |

**Benchmarks and rule-based baselines** (13 assets, t+1 fill, from `reports/production_t1/performance.csv`):

| Strategy | Annual return | Sharpe | Max DD | Beta |
|---|---|---|---|---|
| Equal-weight universe | 22% | 1.31 | −25% | 0.89 |
| SPY | 13% | 0.81 | −29% | 1.00 |
| Top-3 highest volatility (no ML) | 45% | 1.18 | −57% | 1.68 |
| Top-3 12-1 momentum (no ML) | 34% | 1.15 | −36% | 1.29 |
| Top-3 60-day relative strength (no ML) | 35% | 1.27 | −40% | 0.97 |
| Top-3 lowest volatility (no ML) | 9% | 0.89 | −19% | 0.29 |

![Equity curves](reports/figures/equity_curves_production_t1.png)

![Risk vs return](reports/figures/risk_return_production_t1.png)

![Rank IC comparison](reports/figures/ic_comparison.png)

![Rolling IC](reports/figures/rolling_ic.png)

![SHAP importance](reports/figures/shap_importance.png)

### Phase 2 – 102 large-cap stocks

**Model variants:**

| Experiment | Training target | Annual return | Sharpe | Max DD | Beta | Rank IC (t) | IC vs vol-adj. return (t) | Corr. with high-vol rule | Sharpe pct vs random | Years > EW universe |
|---|---|---|---|---|---|---|---|---|---|---|
| `lc100_clean_cs` | raw return | 33% | 1.04 | −47% | 1.63 | 0.017 (2.4) | −0.005 (−0.7) | 0.69 | 93% | 10/12 |
| `lc100_clean_cs_voladj` | return ÷ volatility | 17% | 1.07 | −20% | 0.69 | −0.004 (−0.4) | 0.009 (1.2) | −0.45 | 99% | 6/12 |

Both use the 31 clean features (cross-sectionally ranked), t+1 execution,
return-decile relevance labels and quarterly retraining.

**Benchmarks and rule-based baselines** (top-10, from `reports/lc100_clean_cs/performance.csv`):

| Strategy | Annual return | Sharpe | Max DD | Beta |
|---|---|---|---|---|
| Equal-weight universe | 16% | 0.98 | −29% | 0.97 |
| SPY | 13% | 0.81 | −29% | 1.00 |
| Top-10 highest volatility (no ML) | 31% | 0.97 | −47% | 1.63 |
| Top-10 12-1 momentum (no ML) | 25% | 1.05 | −30% | 1.15 |
| Top-10 60-day relative strength (no ML) | 21% | 1.00 | −34% | 0.96 |
| Top-10 lowest volatility (no ML) | 12% | 0.95 | −19% | 0.50 |

**Stock picking vs sector timing** (`reports/<experiment>/sector_ic.csv`):

| Signal | Within-sector IC (t) | Between-sector IC (t) |
|---|---|---|
| XGBoost, raw target | 0.028 (4.1) | 0.025 (1.7) |
| XGBoost, vol-adjusted target | 0.011 (2.0) | −0.018 (−1.1) |
| Highest volatility (no ML) | 0.030 (3.3) | 0.035 (2.0) |
| 12-1 momentum (no ML) | 0.031 (3.4) | 0.022 (1.3) |

![Phase 2 equity curves](reports/figures/equity_curves_lc100_clean_cs.png)

![Phase 2 risk vs return](reports/figures/risk_return_lc100_clean_cs.png)

![Phase 2 rank IC comparison](reports/figures/ic_comparison_lc100.png)

![Phase 2 rolling IC](reports/figures/rolling_ic_lc100.png)

![Phase 2 SHAP importance](reports/figures/shap_importance_lc100.png)

Full tables per experiment (performance, IC, yearly, regimes, cost
sensitivity, SHAP, selection frequency) are in `reports/<experiment>/`.

## What we learned (research log)

Each entry records the question, what was done, the result, and what changed
because of it. Numbers come from `reports/`.

### Phase 1 – 13 assets: build and diagnose

#### 1. The original backtest looked good only on raw returns

- **Question:** Does the first walk-forward backtest (`walk_forward_results.csv`, 132 weekly periods, 2024-01 → 2026-08) show a useful model?
- **Result:** The top-3 portfolio returned 30% a year against 21% for SPY. But its Sharpe ratio was **1.02**, against **1.89** for simply holding all 13 assets equally. Regressing on SPY gave **beta ≈ 1.5 and alpha ≈ 0**, and the excess return over the equal-weight universe was not significant (t = 0.51, p = 0.61). All of the outperformance came from 2024. The model held NVDA in 81% of weeks.
- **Lesson:** A higher raw return is not evidence of skill when it comes with higher risk. The test was also too short (one bull market) to separate skill from luck.
- **Change:** Built a new evaluation harness (`src/research/`) with an 11-year test period, risk-adjusted and benchmark-relative metrics, rule-based baselines and a random-portfolio test.

#### 2. Over 2015–2026 the model behaves like a "buy volatility" rule

- **Question:** What does the production model do over a long out-of-sample period?
- **Result** (`production_replica`): 39% a year, Sharpe 1.12. That is still below the equal-weight universe (1.39) and at only the **72nd percentile of 1,000 random top-3 portfolios**. The model's scores have an average cross-sectional correlation of **+0.67** with a plain volatility ranking. The no-ML rule "buy the 3 most volatile assets" earned more (46%) with a higher Sharpe (1.20). The model held NVDA in 90% and TSLA in 84% of weeks.
- **Lesson:** The model learned that the riskiest names went up most in this sample. That is a factor tilt, not stock-specific insight.
- **Change:** Added the high-volatility rule and a "correlation with simple signals" diagnostic to every experiment.

#### 3. Same-close execution overstated returns

- **Question:** How much does the timing assumption matter?
- **Result:** Moving the trade from the signal day's close (t+0) to the next close (t+1) cut the annual return from 39.1% to 36.0% and the Sharpe from 1.12 to 1.05.
- **Lesson:** About 3 percentage points a year came from an execution assumption that cannot be met in practice: features computed at the close cannot also be traded at that close.
- **Change:** t+1 execution is now the default. The purge window is defined in trading days from the label end date, and both are unit-tested.

#### 4. Cleaning the features improved every metric, but by sharpening the volatility tilt

- **Question:** SHAP showed that `sma_200`, `sma_20` and `sma_50`, which are raw price *levels*, were among the five most important features. Is the model identifying tickers by price instead of learning patterns?
- **What was done:** Removed the 4 level features, the 4 duplicate annualised-volatility columns and the start-date-dependent `drawdown`, leaving 31 features. Converted the remaining features to within-date percentile ranks.
- **Result** (`clean_cs` vs `production_t1`): rank IC rose from 0.029 to **0.040** (t from 2.1 to 2.8). Annual return rose from 36% to **41%**, Sharpe from 1.05 to **1.14**, and the model beat the equal-weight universe in **9 of 12 years** instead of 7. The price levels disappeared from the top SHAP features.
- **But:** the correlation with the volatility rule *rose* from 0.67 to 0.72, `volatility_252d` became by far the dominant feature, and the maximum drawdown deepened from −38% to −50%.
- **Lesson:** Feature hygiene matters and is measurable. Here, though, cleaner inputs mostly let the model express the same volatility bet more consistently.

#### 5. Removing the ETFs did not change the conclusion

- **Question:** Was the mixed universe (SPY, GLD and TLT ranked against stocks) distorting the results?
- **Result** (`clean_cs_stocks`): IC was 0.043 and Sharpe 1.19, exactly matching the no-ML high-volatility rule (1.19) and below 60-day relative strength (1.36). Correlation with the volatility rule stayed at 0.72.
- **Lesson:** The volatility tilt is not an artefact of mixing asset classes.

#### 6. Measuring skill net of volatility: it is zero

- **Question:** How much of the ranking skill is left once volatility is accounted for?
- **What was done:** Computed the rank IC of each model's scores against the *volatility-adjusted* forward return (5-day return ÷ trailing 60-day volatility).
- **Result:** For all four models trained on raw returns, this IC is between −0.009 and +0.013, with every |t| < 1.
- **Lesson:** **All of the measured ranking skill comes from volatility.** None of it reflects better risk-adjusted selection.

#### 7. Training on a risk-adjusted target removes the tilt, and the remaining signal is nil

- **Question:** If the model is rewarded for return per unit of risk instead of raw return, does it find a real signal?
- **What was done:** Trained on return ÷ volatility (`target="vol_adjusted"`), while still evaluating on raw returns.
- **Result:** The volatility tilt disappeared (correlation −0.05 with all 13 assets, −0.08 for stocks only) and beta fell to 0.67 with all 13 assets. But the IC against raw returns was −0.020 for the 13-asset version and 0.000 for the stocks-only version. Even against its own risk-adjusted target, the 13-asset model's IC was **−0.026 (t = −2.05)**.
  - With all 13 assets, the model shifted to TLT (held 55% of weeks) and GLD (39%). Its turnover nearly tripled (0.91 vs 0.34 per period), so costs began to matter: Sharpe fell from 1.14 at 0 bps to 0.68 at 20 bps.
- **Lesson:** With these price/volume features at a weekly horizon, the model shows **no evidence of a risk-adjusted predictive signal**. This is consistent with weekly returns of large, liquid stocks being close to unpredictable from their own price history.

#### 8. Skill is unstable over time

- **Result:** The one-year rolling IC swings between about −0.06 and +0.13 and was negative through parts of 2019, 2022 and 2025. Every raw-target variant underperformed the equal-weight universe in 2026 so far. The results by market regime (SPY above or below its 200-day average, high or low volatility) differ but are mostly not significant: the bear-market regime has only ~100 periods.
- **Lesson:** A single average IC hides long losing stretches. Any production use would need monitoring and a fallback.

#### 9. Alpha against SPY is the wrong benchmark here

- **Result:** Every strategy, including the plain equal-weight universe, shows "significant" CAPM alpha against SPY. The equal-weight universe has an alpha t-stat of 5.1.
- **Lesson:** The 13 tickers were chosen in 2026 and include the decade's biggest winners (NVDA, TSLA). That is **selection and survivorship bias**, so beating SPY says more about the list than about the model. The fair comparisons are the equal-weight universe, rule-based baselines and random portfolios drawn from the same list.

#### Phase-1 conclusion

The engineering pipeline (ingestion, features, ranking model, API and explanations) works. On 13 assets, the model's recommendations amount to a **volatility/beta tilt plus noise**: no risk-adjusted outperformance, and simple transparent rules do as well. Because the 13-asset list is small and hand-picked, this conclusion needed testing on a broader universe, which is phase 2.

### Phase 2 – 102 large caps: scale and validate

#### 10. Scaling up required changing the label and the portfolio

- **Question:** What has to change to run the same method on ~100 stocks?
- **What was done:**
  - Built a sector-tagged universe in `config/universes.py`, leaving the production 13-asset config untouched.
  - XGBoost's NDCG objective only accepts relevance labels up to 31, so a 1–100 rank fails. Labels became **within-date return deciles (0–9)**.
  - Moved from top-3 to **top-10 (top decile)** portfolios.
  - Retrained quarterly instead of monthly, because the training set is ~8× larger.
  - Stocks listed after 2010 (ABBV, PYPL, UBER, PLTR, …) enter the test once they have a year of history.
- **Check:** after generalising the analysis code from top-3 to top-k, all phase-1 results were reproduced exactly (maximum difference 0.0), confirming the refactor changed nothing.

#### 11. At scale the model looks better, but it is still the volatility tilt

- **Question:** Does the phase-1 finding survive a broader universe?
- **Result** (`lc100_clean_cs`): 33% a year against 16% for the equal-weight universe. Sharpe was 1.04, slightly above the equal-weight universe (0.98) and the top-10 volatility rule (0.97). It beat **93% of random portfolios** and the universe in **10 of 12 years**.
- **But:** beta was **1.63**. The score's correlation with the volatility ranking was **+0.69**, and `volatility_252d` was again by far the largest SHAP feature. Rank IC was 0.017 (t = 2.4), but against volatility-adjusted returns it was **−0.005 (t = −0.7)**. The volatility rule alone earned 31% with the same beta and drawdown, so the model adds about 2 points a year over a one-line rule.
- **Lesson:** a larger, less hand-picked universe made the results *more* convincing on the surface. The diagnostics that exposed the tilt in phase 1 exposed it again. Better-looking numbers are a reason to check harder, not to stop.

#### 12. Sector analysis: no stock-picking skill beyond volatility

- **Question:** Is the model picking good *sectors*, or good stocks *within* sectors?
- **What was done:** Split rank IC into a within-sector part (ranking stocks inside each sector) and a between-sector part (ranking sector averages). Also backtested a sector-neutral version, which ranks each stock against its own sector's average score.
- **Result:**
  - The portfolio overweights Information Technology by **+23 percentage points** and underweights Health Care, Consumer Staples and Financials.
  - Within-sector IC is 0.028 (t = 4.1), which looks like stock-picking skill. But the plain volatility rule scores **0.030** within sectors, and momentum scores 0.031.
  - The sector-neutral portfolio performs almost identically (Sharpe 1.06 vs 1.04).
- **Lesson:** even inside each sector, the model is picking the most volatile names. Sector neutrality removes a sector bet, not the volatility bet.

#### 13. A volatility-adjusted target turns it into a defensive portfolio, with no selection skill

- **Question:** At scale, does training on return ÷ volatility reveal any real signal?
- **Result** (`lc100_clean_cs_voladj`):
  - The model flipped from high to **low volatility** (correlation −0.45 with the volatility rule) and now holds utilities and consumer staples (SO, DUK, PEP, PG, KO, JNJ).
  - It matched the universe's return (16.8% vs 16.4%) with beta 0.69 and a −20% maximum drawdown instead of −29%. Sharpe was 1.07, and gross Sharpe beat 99% of random portfolios.
  - Its excess return over the universe is essentially zero (t = 0.03). Volatility-adjusted IC is 0.009 (t = 1.2), not significant.
  - It trades 71% of the portfolio every week. At 10 bps costs its Sharpe falls to 0.95, below the equal-weight universe.
- **Lesson:** what remains is the well-documented **low-volatility effect**: similar returns at lower risk. It is available more cheaply through a low-volatility rule or ETF. The model does not add selection skill on top of it.

#### 14. Survivorship bias favours exactly this strategy

- **Observation:** the raw-target model's most-held stocks were TSLA (94% of weeks), AMD (93%), NVDA (78%) and PLTR (42%).
- **Lesson:** several of these are in the S&P 100 today *because* their volatile rise succeeded. A current constituent list includes the volatile winners and drops volatile stocks that collapsed and left the index, so a "buy volatility" strategy is the one this bias flatters most. The phase-2 returns are therefore an upper bound. A point-in-time universe is the most important next step.

#### Overall conclusion

Across 8 experiments, two universes and ~600 out-of-sample weeks, the evidence points the same way:

- **Trained on raw returns,** the XGBoost ranker is a **high-volatility, high-beta tilt**.
- **Trained on risk-adjusted returns,** it becomes a **low-volatility tilt**.
- **In neither case** does it show statistically meaningful stock-selection skill once volatility is accounted for, and simple rules replicate it.

For a trader, the recommendations do not provide an edge. The only robust effect, lower risk at a similar return, is a known factor that is available more cheaply. The durable outputs of the project are the evaluation framework and diagnostics that showed this, including when the headline numbers looked convincing.

## Explainability

`GET /recommendations/{ticker}/explanation?top_k=5` returns, for that ticker's
latest score, the **per-prediction SHAP contribution** of each feature
(TreeSHAP computed natively by XGBoost with `pred_contribs=True`). Example
response shape (values illustrative):

```json
{
  "ticker": "NVDA",
  "ranking_score": 0.84,
  "base_score": 0.12,
  "top_features": [
    {"feature_name": "volatility_252d", "feature_value": 0.031,
     "contribution": 0.41, "feature_importance": 0.08}
  ]
}
```

`base_score + Σ contributions = ranking_score` exactly (tested in
`tests/test_api_explanation.py`). Earlier versions returned the model's
*global* feature importances, which were identical for every ticker and could
not explain an individual recommendation.

For research, SHAP contributions are stored for every out-of-sample prediction
in the walk-forward, and averaged absolute contributions are reported in
`reports/<experiment>/shap_importance.csv`.

## API and dashboard

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/stocks` | Ticker universe |
| GET | `/market/{ticker}` | Recent OHLCV |
| GET | `/features/{ticker}` | Latest engineered features |
| GET | `/recommendations` | Latest ranked recommendations |
| GET | `/recommendations/{ticker}` | Latest recommendation for one ticker |
| GET | `/recommendations/{ticker}/explanation?top_k=5` | Per-prediction SHAP explanation |
| POST | `/recommendations/refresh` | Re-score the latest features and store recommendations |

The Streamlit dashboard (`app.py`) has four views:

| View | Contents | Needs API |
|---|---|---|
| Recommendations | Latest ranked list, with a caveat summarising the research finding | yes |
| Stock Explorer | Recent prices for a ticker | yes |
| Model Insights | Per-prediction SHAP contribution chart for the selected ticker | yes |
| **Backtest & Research** | Status of every experiment (✅ analysed / ⏳ pending analysis / ⬜ not run, with the command to compute it), a cross-experiment comparison, and per-experiment tabs: interactive equity curves, strategy table, rolling IC, yearly and regime stability, cost sensitivity, factor exposure, SHAP, holdings and sector analysis. The research log is rendered directly from this README. | no – reads `reports/` |

New experiments appear in the research view automatically once analysed.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Research pipeline (no database needed – downloads data from Yahoo Finance):**

```bash
python -m scripts.run_walk_forward_research          # all 8 experiments; ~2 min each for
                                                     # 13 assets, ~10 min each for 102 stocks
python -m scripts.analyze_research production_replica production_t1 clean_cs \
    clean_cs_stocks clean_cs_voladj clean_cs_stocks_voladj \
    lc100_clean_cs lc100_clean_cs_voladj
python -m scripts.summarize_research                 # cross-experiment table
python -m scripts.make_figures                       # reports/figures/*.png
```

Add `--source db` to the first two commands to use the PostgreSQL tables instead.

**Production pipeline (PostgreSQL):** copy `.env.example` to `.env` and set
`DATABASE_URL` (or `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`), then

```bash
python -m scripts.load_assets
python -m scripts.update_market_data
python -m scripts.build_market_features
python -m scripts.build_training_data
python -m scripts.train_ranking_model
python -m scripts.build_recommendations
uvicorn src.api.main:app --reload
streamlit run app.py
```

**Tests (no database or network):**

```bash
python -m pytest -q
```

## Repository layout

```
config/assets.py         production universe (13 assets)
config/universes.py      research universes (13 assets, 102 large caps + sectors)
src/ingestion/           download + validation
src/database/            PostgreSQL access
src/features/            feature engine (columns.py = single feature list + clean set)
src/recommendation/      training data, XGBoost ranker/regressor, engine
src/research/            walk-forward engine, labels, backtest + metrics
src/services/, src/api/  FastAPI service layer and routes
src/dashboard/           API client and the Backtest & Research view
app.py                   Streamlit dashboard
scripts/                 pipeline, research and (legacy) evaluation scripts
  run_walk_forward_research.py   step 1: out-of-sample predictions (8 experiments)
  analyze_research.py            step 2: metrics -> reports/<experiment>/
  summarize_research.py          step 3: cross-experiment table
  make_figures.py                step 4: reports/figures/
reports/                 generated research tables, figures and analysis logs
tests/                   leakage, metric, API and dashboard tests (20)
```

The earlier evaluation scripts (`scripts/evaluate_*.py`, `scripts/walk_forward_backtest.py`,
`scripts/backtest_*.py`) and their CSV outputs are kept for reference; the
`src/research/` harness supersedes them.

## Key concepts (glossary)

How each concept is used in this project.

| Concept | Meaning | Role here |
|---|---|---|
| **Walk-forward validation** | Train only on data before each test date, step forward in time, repeat. | The only evaluation used for the reported results. A random train/test split would leak future market conditions into training. |
| **Look-ahead bias** | Using information that was not available at decision time. | Prevented by backward-only features (unit-tested) and t+1 execution. |
| **Purging** | Dropping training rows whose labels overlap the test period. | A 5-day label from day *t* depends on prices up to *t+5*, so such rows are excluded until those prices exist. |
| **Survivorship bias** | Testing only on assets that still exist today, ignoring those that failed or left the index. | The biggest remaining caveat (entries 9 and 14): it inflates the high-volatility tilt the model learned. |
| **Learning-to-rank / NDCG** | Training a model to order items, scoring it mostly on how well it orders the top of each list. | Each date is a "query"; assets are ranked by expected 5-day return. |
| **Rank IC (information coefficient)** | Spearman correlation between predicted scores and realised returns across assets on one date, averaged over dates. | The main measure of ranking skill. In equities, ~0.02–0.05 is typical for a real signal, so small values are not automatically useless. |
| **IC t-stat** | Mean IC ÷ its standard error over time. | Whether the average IC is distinguishable from zero; about 2 or more is the usual threshold. |
| **Volatility-adjusted IC** | IC measured against return ÷ volatility instead of raw return. | Separates "picks the right stocks" from "picks the riskiest stocks" (entry 6). |
| **Sharpe ratio** | Annualised mean return ÷ annualised volatility. | Return per unit of risk. The model's higher raw returns did not translate into a higher Sharpe. |
| **Maximum drawdown** | Largest peak-to-trough fall of the portfolio value. | A practical measure of pain: −47% for the phase-2 model against −29% for the universe. |
| **Beta / CAPM alpha** | Beta is sensitivity to market moves; alpha is the return left after accounting for beta. | Beta of 1.5–1.6 explained most of the model's outperformance. |
| **Information ratio / active return** | Return in excess of a benchmark, and that excess ÷ its volatility. | Measured against the equal-weight universe, the fair benchmark for a stock picker. |
| **Factor exposure** | How strongly a strategy behaves like a known factor (momentum, volatility, size, …). | Measured as the correlation between the model score and simple signals; +0.67 to +0.72 with volatility. |
| **Low-volatility anomaly** | Long-run finding that low-risk stocks earn better *risk-adjusted* returns than theory predicts. | Explains what the volatility-adjusted model rediscovered (entry 13). |
| **Turnover** | Fraction of the portfolio traded each rebalance. | Drives costs: 35% a week for the raw-target model, 71% for the volatility-adjusted one. |
| **SHAP (TreeSHAP)** | Splits a single prediction into additive per-feature contributions. | Powers the per-ticker explanation API and the out-of-sample feature-importance analysis that exposed the volatility reliance. |
| **Random-portfolio test** | Compares the strategy with many randomly picked portfolios from the same universe. | A luck check: 63–99th percentile depending on the experiment. |

## Limitations

| Limitation | Why it matters |
|---|---|
| **Universe is not point-in-time.** Phase 1 is 13 hand-picked tickers; phase 2 is 102 *current* large caps. | Stocks that collapsed or left the index are missing, which flatters high-volatility strategies most (entry 14). All return figures are upper bounds. |
| **Only one horizon (5 days) was tested.** | Price-based signals such as momentum are documented mainly at monthly horizons; the weekly horizon may be the wrong place to look. |
| **Flat 5 bps costs, closing prices, long-only.** | Real costs depend on spread and size; the long-short spread is not a tradable result without shorting costs. |
| **No hyper-parameter search.** | Deliberate, to avoid leakage. The model may be poorly tuned, which could understate its potential. |
| **Price and volume features only.** | All 31 clean features are transformations of the same price history, so the model can only learn what that history contains. |
| **Production model not retrained.** `models/xgboost_ranker.json` is still the original 40-feature, same-close model. | The API serves a model the research shows is the weaker variant. |
| **Data source.** yfinance adjusted closes are back-adjusted for dividends and can change between downloads. | Results can shift slightly on re-download; a versioned data snapshot would fix this. |

## Future work: what more could be done, and why

Each item comes from a specific result above. The research log entry that
motivated it is cited, along with how it would be done and how to read the
outcome. Items are in priority order.

### 1. Point-in-time universe with delisted stocks

- **Why:** survivorship bias is the most likely reason the backtests look profitable at all.
  - In phase 1 the plain equal-weight universe had a CAPM alpha t-stat of 5.1 against SPY (entry 9). That is a property of the ticker list, not of any model.
  - In phase 2 the model's favourite holdings (TSLA 94% of weeks, AMD 93%, NVDA 78%, PLTR 42%) are in the index *because* they succeeded (entry 14).
  - A volatility tilt is exactly the strategy this bias rewards.
- **How:** historical index membership with delisting returns (e.g. CRSP, Norgate, Sharadar). On each test date, only stocks that were in the index *on that date* are eligible. Delisted stocks' final returns are included.
- **How to read the outcome:** if the high-volatility strategy's returns shrink sharply, entry 14 is confirmed and the phase-2 returns were mostly bias. If they hold up, the volatility premium in this period was real, though still not model skill.

### 2. Beta-neutral and factor-neutral targets and portfolios

- **Why:** every model variant was dominated by one risk exposure.
  - Raw-target models had a beta of 1.55–1.63 (entries 2 and 11).
  - Sector neutrality did not remove the volatility bet (entry 12).
  - Dividing returns by volatility overshot into a *low*-volatility bet (correlation −0.45 with the volatility rule, entry 13). Simple scaling is not the same as neutrality.
- **How:** on each date, regress stock returns on their exposures (beta, volatility, momentum, size, sector) and train on the **residual** return, the part no known factor explains. Evaluate with a long-short portfolio constrained to zero net beta and zero net sector weights.
- **How to read the outcome:** a residual IC with t > 2, positive in most years, would be the first evidence of genuine stock-selection skill. A residual IC near zero would confirm that the features contain no information beyond known factors.

### 3. Broader universe (S&P 500 + S&P 400) with size-based costs

- **Why:**
  - **Statistical power.** The per-date IC standard deviation fell from ~0.34 with 13 assets to ~0.18 with 102 (it scales roughly with 1/√N). The phase-2 IC t-stats (~2) are still near the significance threshold, and ~900 stocks would sharpen them considerably.
  - **Less efficient prices.** Research (e.g. Gu, Kelly & Xiu, 2020, *Empirical Asset Pricing via Machine Learning*) finds price-based ML signals are strongest in smaller, less-followed stocks. Large caps are the hardest place to find an edge.
  - **Costs decide the answer.** The volatility-adjusted model's edge disappeared at 10 bps (entry 13). Small-stock signals usually trade more and cost more, so a flat 5 bps would overstate them badly.
- **How:** add mid caps, tag stocks by size, and charge each trade a cost based on the stock's average daily dollar volume and spread. Report IC and net returns **by size bucket**. Small caps (S&P 600) only with an explicit survivorship caveat, because delistings are far more common there.
- **How to read the outcome:** if IC rises in mid caps but net returns do not, the signal exists but is not tradable, a common and informative result. If net returns survive realistic costs, it is worth pursuing.

### 4. Longer horizon (21 days) and turnover control

- **Why:**
  - Weekly IC is small (0.017 in phase 2) and unstable. The rolling one-year IC swung between about −0.06 and +0.13 (entry 8).
  - Turnover was 35–71% of the portfolio every week, which made costs decisive (entry 13).
  - 12-1 momentum, one of the best-documented equity signals, is a monthly-horizon effect. Testing it on 5-day returns may simply be the wrong horizon.
- **How:** the harness already supports any horizon (`WalkForwardConfig.horizon`). Run 21-day labels with monthly rebalancing. Separately, keep weekly signals but add a **holding buffer**: only sell a stock when its rank drops well below the cutoff, not when it slips one place.
- **How to read the outcome:** a higher IC IR and lower turnover at 21 days, with better net Sharpe, would show the weekly horizon was hurting the signal.

### 5. Information beyond price history

- **Why:** all 31 clean features are transformations of the same price and volume series. SHAP showed the model reduces them mostly to one quantity, long-run volatility (`volatility_252d` was the top feature in every raw-target experiment). The model cannot learn information that isn't in its inputs.
- **How:** add fundamentals (valuation, profitability, earnings revisions) and text-based signals (e.g. news sentiment from a finance-tuned language model such as FinBERT).
- **How to read the outcome:** measure the *incremental* IC: does the new score still predict returns after controlling for volatility and momentum? A new feature that only re-expresses a known factor adds nothing.

### 6. Model comparison and nested tuning

- **Why:** no hyper-parameters were tuned (to avoid leakage), and the XGBoost ranker was never compared with simpler models. Given entries 2, 11 and 13, a linear model on the same features might match it, and complexity is only justified if it adds out-of-sample value.
- **How:** inside each walk-forward training window, run a *nested* time-ordered validation to choose parameters. Compare ridge regression, XGBoost regression, the XGBoost ranker and LightGBM on the same purged folds.
- **How to read the outcome:** if a linear model performs as well, the simpler model should be preferred for robustness and explainability.

### 7. Risk overlay and regime awareness, with caution

- **Why:**
  - The raw-target phase-2 model lost 42% in 2022, when the universe lost 12%.
  - IC was higher when SPY was below its 200-day average: 0.040 vs 0.012 in phase 2, and 0.065 vs 0.035 in phase-1 `clean_cs`.
  - The bear-market regime has only ~100 weeks, so these differences are **not statistically reliable**.
- **How:** first, *volatility targeting* (scale portfolio exposure so expected volatility stays constant). This is standard and needs no prediction. Only then test regime-conditional models, with the regime rule fixed in advance.
- **How to read the outcome:** a lower drawdown with no loss of Sharpe out-of-sample would justify the overlay. Regime-switching rules fitted on ~100 bear-market weeks are very likely to overfit, so they would need much more evidence.

### 8. Statistical rigour for multiple experiments

- **Why:**
  - 8 model experiments were run in total (6 in phase 1, 2 in phase 2), each compared with 5 rule-based baselines. The best of many tries looks better than it really is (selection bias across experiments).
  - The random-portfolio test does not control for beta. The volatility-adjusted model's "99th percentile" Sharpe is partly just low risk (entry 13).
  - The model's ~2.4-point margin over the volatility rule in phase 2 (entry 11) has not been formally tested.
- **How:**
  - Deflated Sharpe ratio (Bailey & López de Prado), which adjusts for the number of trials.
  - Beta-matched random portfolios.
  - A paired test of weekly returns, model minus volatility rule.
- **How to read the outcome:** if the deflated Sharpe is not significant, the headline results are consistent with having picked the best of many noisy experiments.

### 9. Production changes

- **Why:** the API serves the original 40-feature, same-close model, which the research shows is the weaker variant (entries 3 and 4). Its "confidence" field is only a rank percentile.
- **How:**
  - Retrain the production model with the clean features and t+1 labels.
  - Add model monitoring to the dashboard: rolling IC, correlation with the volatility rule, and turnover, with alerts when IC turns negative for a sustained period.
  - Replace "confidence" with a calibrated measure (e.g. historical hit rate for that rank bucket), or remove it.
- **How to read the outcome:** the system would then serve the best-evidenced model and show users, in real time, when it stops working.
