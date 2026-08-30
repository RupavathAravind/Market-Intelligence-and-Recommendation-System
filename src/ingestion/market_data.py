import yfinance as yf
from datetime import timedelta
import pandas as pd
from pathlib import Path
from config.assets import ASSETS
from src.ingestion.validation import validate_market_data
from src.database.market_data import upsert_market_data


from config.settings import (
    DEFAULT_PERIOD,
    RAW_DATA_DIR,
    MARKET_DATA_FILENAME,
)


def fetch_market_data(ticker: str,period: str = DEFAULT_PERIOD, start: str | None = None,) -> pd.DataFrame:
    """
    Fetch and normalize historical market data for a single ticker.
    """

    if ticker not in ASSETS:
        raise ValueError(f"Unknown ticker: {ticker}")

    download_args = {
    "auto_adjust": False,
    "progress": False,
}

    if start is not None:
        download_args["start"] = start
    else:
        download_args["period"] = period

    data = yf.download(
        ticker,
        **download_args,
    )

    if data.empty:
        raise ValueError(f"No data returned for {ticker}")

    # Handle yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data.reset_index()
    data.columns.name = None

    data = data.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "Adj Close": "adj_close",
        }
    )

    data["ticker"] = ticker

    return data[
        [
            "date",
            "ticker",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
        ]
    ]
    
def fetch_all_market_data(period: str = DEFAULT_PERIOD,) -> pd.DataFrame:
    """
    Fetch historical market data for all configured assets.
    """

    all_data = []

    for ticker in ASSETS:
        print(f"Fetching {ticker}...")

        data = fetch_market_data(
            ticker=ticker,
            period=period,
        )

        all_data.append(data)

    return pd.concat(all_data, ignore_index=True)

def save_market_data(data: pd.DataFrame,filename: str = MARKET_DATA_FILENAME,):
    """
    Validate and save market data to the raw data directory.
    """

    validate_market_data(data)

    output_dir = RAW_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / filename

    data.to_csv(output_path, index=False)

    print(f"Saved market data to {output_path}")

    upsert_market_data(data)

def update_market_data() -> pd.DataFrame:
    """
    Update the local market-data file with newly available data.

    If no existing dataset exists, download the default historical period.
    Otherwise, download data starting shortly before the latest local date
    and merge it with the existing dataset.
    """

    output_path = RAW_DATA_DIR / MARKET_DATA_FILENAME

    if not output_path.exists():
        print("No existing market data found.")
        print(f"Downloading default period: {DEFAULT_PERIOD}")

        data = fetch_all_market_data(DEFAULT_PERIOD)
        save_market_data(
            data,
            MARKET_DATA_FILENAME,
        )

        return data

    print("Existing market data found.")
    print("Loading local dataset...")

    existing_data = pd.read_csv(
        output_path,
        parse_dates=["date"],
    )

    updated_data = []

    for ticker in ASSETS:
        ticker_data = existing_data[
            existing_data["ticker"] == ticker
        ]

        if ticker_data.empty:
            print(f"No existing data for {ticker}. Downloading...")
            new_data = fetch_market_data(
                ticker,
                period=DEFAULT_PERIOD,
            )
        else:
            latest_date = ticker_data["date"].max()

            print(
                f"Updating {ticker} from "
                f"{latest_date.date()}..."
            )

            start_date = (
                latest_date - timedelta(days=5)
            ).strftime("%Y-%m-%d")

            new_data = fetch_market_data(
                ticker,
                start=start_date,
            )

        updated_data.append(new_data)

    new_data = pd.concat(
        updated_data,
        ignore_index=True,
    )

    combined_data = pd.concat(
        [existing_data, new_data],
        ignore_index=True,
    )

    combined_data = combined_data.drop_duplicates(
        subset=["ticker", "date"],
        keep="last",
    )

    combined_data = combined_data.sort_values(
        ["ticker", "date"]
    ).reset_index(drop=True)

    save_market_data(
    combined_data,
    MARKET_DATA_FILENAME,
    )

    return combined_data


