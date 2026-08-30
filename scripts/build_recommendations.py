from src.recommendation.engine import (
    generate_and_save_recommendations,
)


def main():

    print("Generating recommendations...")

    recommendations = (
        generate_and_save_recommendations()
    )

    print(
        f"Generated {len(recommendations)} "
        "recommendations."
    )

    print("\nToday's Recommendations")
    print("=" * 70)

    print(
        recommendations[
            [
                "rank",
                "ticker",
                "ranking_score",
                "recommendation",
                "confidence",
            ]
        ].to_string(
            index=False,
            formatters={
                "ranking_score": "{:.6f}".format,
                "confidence": "{:.2f}".format,
            },
        )
    )

    print(
        "\nRecommendations saved to PostgreSQL."
    )


if __name__ == "__main__":
    main()
