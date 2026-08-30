from src.recommendation.ranking_model import (
    train_ranking_model,
)


def main():

    print("Training cross-sectional ranking model...")

    train_ranking_model()

    print("\nRanking model training complete.")


if __name__ == "__main__":
    main()
