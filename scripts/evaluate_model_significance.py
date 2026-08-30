import numpy as np
import pandas as pd

from scipy import stats


RESULTS_PATH = "walk_forward_results.csv"

BOOTSTRAP_ITERATIONS = 10000

RANDOM_SEED = 42


def bootstrap_mean(values, iterations=10000):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    values = np.asarray(values)

    means = np.empty(iterations)

    for i in range(iterations):

        sample = rng.choice(
            values,
            size=len(values),
            replace=True,
        )

        means[i] = sample.mean()

    lower = np.percentile(
        means,
        2.5,
    )

    upper = np.percentile(
        means,
        97.5,
    )

    return (
        values.mean(),
        lower,
        upper,
    )


def summarize_difference(
    df,
    strategy_column,
    benchmark_column,
    name,
):

    difference = (
        df[strategy_column]
        - df[benchmark_column]
    ).dropna()

    mean_diff = difference.mean()

    median_diff = difference.median()

    win_rate = (
        difference > 0
    ).mean()

    mean_diff, ci_low, ci_high = (
        bootstrap_mean(
            difference,
            BOOTSTRAP_ITERATIONS,
        )
    )

    t_stat, t_pvalue = (
        stats.ttest_1samp(
            difference,
            0,
        )
    )

    try:
        wilcoxon_stat, wilcoxon_pvalue = (
            stats.wilcoxon(
                difference
            )
        )
    except ValueError:

        wilcoxon_stat = np.nan
        wilcoxon_pvalue = np.nan

    print(
        f"\n{name}"
    )

    print("-" * 65)

    print(
        f"Observations:              "
        f"{len(difference)}"
    )

    print(
        f"Mean excess return:        "
        f"{mean_diff:.6f}"
    )

    print(
        f"Median excess return:      "
        f"{median_diff:.6f}"
    )

    print(
        f"Win rate vs benchmark:     "
        f"{win_rate:.2%}"
    )

    print(
        f"95% bootstrap CI:          "
        f"[{ci_low:.6f}, "
        f"{ci_high:.6f}]"
    )

    print(
        f"One-sample t-test p-value: "
        f"{t_pvalue:.6f}"
    )

    print(
        f"Wilcoxon p-value:          "
        f"{wilcoxon_pvalue:.6f}"
    )


def main():

    print(
        "Evaluating model statistical significance..."
    )

    df = pd.read_csv(
        RESULTS_PATH
    )

    print(
        f"Loaded {len(df)} walk-forward periods."
    )

    print(
        "\nReturn Comparison"
    )

    print("=" * 65)

    summarize_difference(
        df,
        "equal_return",
        "spy_return",
        "Top-3 vs SPY",
    )

    summarize_difference(
        df,
        "equal_return",
        "universe_return",
        "Top-3 vs Equal-Weight Universe",
    )

    print(
        "\nOverall Return Statistics"
    )

    print("=" * 65)

    columns = [
        "equal_return",
        "universe_return",
        "spy_return",
    ]

    print(
        df[columns].describe()
    )

    print(
        "\nStatistical significance analysis complete."
    )


if __name__ == "__main__":
    main()
