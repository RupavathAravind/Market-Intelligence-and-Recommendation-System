import os

from dotenv import load_dotenv
from sqlalchemy import create_engine


load_dotenv()


def _database_url() -> str:
    """Build the connection URL.

    DATABASE_URL (as documented in .env.example) takes precedence;
    otherwise the URL is assembled from DB_HOST / DB_PORT / DB_NAME /
    DB_USER / DB_PASSWORD.
    """
    url = os.getenv("DATABASE_URL")

    if url:
        return url

    return (
        f"postgresql+psycopg2://{os.getenv('DB_USER', '')}:"
        f"{os.getenv('DB_PASSWORD', '')}"
        f"@{os.getenv('DB_HOST', 'localhost')}:"
        f"{os.getenv('DB_PORT', '5432')}/"
        f"{os.getenv('DB_NAME', 'market_intelligence')}"
    )


DATABASE_URL = _database_url()


# create_engine is lazy: no connection is opened until the engine is used,
# so importing this module without a running database is safe.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)
