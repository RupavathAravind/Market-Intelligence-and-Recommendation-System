"""Research universes.

The production pipeline (ingestion, PostgreSQL, API) uses config/assets.py
and is unaffected by this file. These universes are used only by the
research harness (src/research/).

LARGE_CAP_100 is approximately the S&P 100 constituent list (one share
class per company). It is a *current* list, so it still carries
survivorship bias: companies that shrank or were acquired before today are
missing. The bias is much weaker than a hand-picked list of 13 winners, and
it is documented in the README.

Each entry: ticker -> (name, GICS sector).
"""

from config.assets import ASSETS


MARKET_PROXY = "SPY"  # required by the beta / relative-return features

CORE_13 = dict(ASSETS)

LARGE_CAP_100 = {
    # Information Technology
    "AAPL": ("Apple", "Information Technology"),
    "MSFT": ("Microsoft", "Information Technology"),
    "NVDA": ("NVIDIA", "Information Technology"),
    "AVGO": ("Broadcom", "Information Technology"),
    "ORCL": ("Oracle", "Information Technology"),
    "CRM": ("Salesforce", "Information Technology"),
    "ADBE": ("Adobe", "Information Technology"),
    "AMD": ("Advanced Micro Devices", "Information Technology"),
    "CSCO": ("Cisco", "Information Technology"),
    "ACN": ("Accenture", "Information Technology"),
    "IBM": ("IBM", "Information Technology"),
    "INTC": ("Intel", "Information Technology"),
    "INTU": ("Intuit", "Information Technology"),
    "NOW": ("ServiceNow", "Information Technology"),
    "QCOM": ("Qualcomm", "Information Technology"),
    "TXN": ("Texas Instruments", "Information Technology"),
    "PLTR": ("Palantir", "Information Technology"),
    # Communication Services
    "GOOGL": ("Alphabet", "Communication Services"),
    "META": ("Meta Platforms", "Communication Services"),
    "NFLX": ("Netflix", "Communication Services"),
    "DIS": ("Walt Disney", "Communication Services"),
    "CMCSA": ("Comcast", "Communication Services"),
    "T": ("AT&T", "Communication Services"),
    "VZ": ("Verizon", "Communication Services"),
    "TMUS": ("T-Mobile US", "Communication Services"),
    "CHTR": ("Charter Communications", "Communication Services"),
    # Consumer Discretionary
    "AMZN": ("Amazon", "Consumer Discretionary"),
    "TSLA": ("Tesla", "Consumer Discretionary"),
    "HD": ("Home Depot", "Consumer Discretionary"),
    "MCD": ("McDonald's", "Consumer Discretionary"),
    "NKE": ("Nike", "Consumer Discretionary"),
    "LOW": ("Lowe's", "Consumer Discretionary"),
    "SBUX": ("Starbucks", "Consumer Discretionary"),
    "BKNG": ("Booking Holdings", "Consumer Discretionary"),
    "GM": ("General Motors", "Consumer Discretionary"),
    "F": ("Ford", "Consumer Discretionary"),
    "UBER": ("Uber", "Industrials"),
    # Consumer Staples
    "WMT": ("Walmart", "Consumer Staples"),
    "COST": ("Costco", "Consumer Staples"),
    "PG": ("Procter & Gamble", "Consumer Staples"),
    "KO": ("Coca-Cola", "Consumer Staples"),
    "PEP": ("PepsiCo", "Consumer Staples"),
    "PM": ("Philip Morris", "Consumer Staples"),
    "MO": ("Altria", "Consumer Staples"),
    "MDLZ": ("Mondelez", "Consumer Staples"),
    "CL": ("Colgate-Palmolive", "Consumer Staples"),
    "TGT": ("Target", "Consumer Staples"),
    # Health Care
    "LLY": ("Eli Lilly", "Health Care"),
    "UNH": ("UnitedHealth", "Health Care"),
    "JNJ": ("Johnson & Johnson", "Health Care"),
    "ABBV": ("AbbVie", "Health Care"),
    "MRK": ("Merck", "Health Care"),
    "ABT": ("Abbott", "Health Care"),
    "TMO": ("Thermo Fisher", "Health Care"),
    "DHR": ("Danaher", "Health Care"),
    "PFE": ("Pfizer", "Health Care"),
    "AMGN": ("Amgen", "Health Care"),
    "ISRG": ("Intuitive Surgical", "Health Care"),
    "GILD": ("Gilead", "Health Care"),
    "BMY": ("Bristol-Myers Squibb", "Health Care"),
    "MDT": ("Medtronic", "Health Care"),
    "CVS": ("CVS Health", "Health Care"),
    # Financials
    "JPM": ("JPMorgan Chase", "Financials"),
    "BRK-B": ("Berkshire Hathaway", "Financials"),
    "V": ("Visa", "Financials"),
    "MA": ("Mastercard", "Financials"),
    "BAC": ("Bank of America", "Financials"),
    "WFC": ("Wells Fargo", "Financials"),
    "GS": ("Goldman Sachs", "Financials"),
    "MS": ("Morgan Stanley", "Financials"),
    "C": ("Citigroup", "Financials"),
    "AXP": ("American Express", "Financials"),
    "BLK": ("BlackRock", "Financials"),
    "SCHW": ("Charles Schwab", "Financials"),
    "COF": ("Capital One", "Financials"),
    "USB": ("U.S. Bancorp", "Financials"),
    "BK": ("BNY Mellon", "Financials"),
    "MET": ("MetLife", "Financials"),
    "AIG": ("AIG", "Financials"),
    "PYPL": ("PayPal", "Financials"),
    # Industrials
    "GE": ("GE Aerospace", "Industrials"),
    "CAT": ("Caterpillar", "Industrials"),
    "RTX": ("RTX", "Industrials"),
    "HON": ("Honeywell", "Industrials"),
    "UNP": ("Union Pacific", "Industrials"),
    "BA": ("Boeing", "Industrials"),
    "DE": ("Deere", "Industrials"),
    "LMT": ("Lockheed Martin", "Industrials"),
    "UPS": ("UPS", "Industrials"),
    "GD": ("General Dynamics", "Industrials"),
    "MMM": ("3M", "Industrials"),
    "FDX": ("FedEx", "Industrials"),
    "EMR": ("Emerson Electric", "Industrials"),
    # Energy
    "XOM": ("Exxon Mobil", "Energy"),
    "CVX": ("Chevron", "Energy"),
    "COP": ("ConocoPhillips", "Energy"),
    # Utilities
    "NEE": ("NextEra Energy", "Utilities"),
    "DUK": ("Duke Energy", "Utilities"),
    "SO": ("Southern Company", "Utilities"),
    # Real Estate
    "AMT": ("American Tower", "Real Estate"),
    "SPG": ("Simon Property Group", "Real Estate"),
    # Materials
    "LIN": ("Linde", "Materials"),
}

UNIVERSES = {
    "core13": CORE_13,
    "largecap100": LARGE_CAP_100,
}


def tickers_for(universe: str) -> list[str]:
    """Tickers to download for a universe (always includes the market proxy)."""
    tickers = list(UNIVERSES[universe])
    if MARKET_PROXY not in tickers:
        tickers.append(MARKET_PROXY)
    return tickers


def sector_map(universe: str) -> dict[str, str]:
    """Ticker -> sector, where the universe defines sectors."""
    return {
        ticker: value[1]
        for ticker, value in UNIVERSES[universe].items()
        if isinstance(value, tuple)
    }
