from sqlalchemy import text

from config.assets import ASSETS
from src.database.connection import engine


def load_assets():
    with engine.begin() as connection:
        for ticker, name in ASSETS.items():
            connection.execute(
                text("""
                    INSERT INTO assets (ticker, name)
                    VALUES (:ticker, :name)
                    ON CONFLICT (ticker)
                    DO UPDATE SET name = EXCLUDED.name;
                """),
                {
                    "ticker": ticker,
                    "name": name,
                },
            )


def main():
    load_assets()

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT ticker, name FROM assets ORDER BY ticker;")
        )

        for ticker, name in result:
            print(f"{ticker}: {name}")


if __name__ == "__main__":
    main()
