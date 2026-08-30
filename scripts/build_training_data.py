from src.recommendation.training_data import (
    build_and_save_training_dataset,
)


def main():
    print("Building recommendation training dataset...")

    df = build_and_save_training_dataset()

    print(f"Built {len(df)} training rows.")
    print("Training table: recommendation_training_data")

    print("\nTarget statistics:")
    print(df["target_return_5d"].describe())


if __name__ == "__main__":
    main()
