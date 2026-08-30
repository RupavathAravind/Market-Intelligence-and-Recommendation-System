from src.recommendation.model import train_model


def main():
    print("Training recommendation model...")
    train_model()
    print("\nModel training complete.")


if __name__ == "__main__":
    main()
