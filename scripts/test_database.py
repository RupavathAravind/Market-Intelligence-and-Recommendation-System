from sqlalchemy import text

from src.database.connection import engine


def main():
    with engine.connect() as connection:
        result = connection.execute(text("SELECT current_user, current_database();"))
        user, database = result.fetchone()

        print(f"Connected successfully.")
        print(f"User: {user}")
        print(f"Database: {database}")


if __name__ == "__main__":
    main()
