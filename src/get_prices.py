import os
import sys
from datetime import date, timedelta
import yfinance as yf
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
try:
    from config import LOOKBACK_DAYS, TICKERS
except ImportError:
    from src.config import LOOKBACK_DAYS, TICKERS

# TRADEOFF NOTE:
# Pulling a 30-day window matches the NewsAPI 30-day free-tier limit, ensuring news coverage is distributed across the dataset.
# Buffer of 35 additional days is fetched for price data to allow rolling technical indicators (e.g. 20-day Moving Average, 14-day RSI)
# to warm up before dropping NaNs.

end_date = date.today()
start_date = end_date - timedelta(days=LOOKBACK_DAYS + 35)

for ticker in TICKERS:
    df = yf.download(
        ticker,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval="1d",
        multi_level_index=False
    )
    df.reset_index(inplace=True)
    df.to_csv(f"data/raw/{ticker}_prices.csv", index=False)
    print(f"Saved {ticker}: {len(df)} rows (matching news window lookback: {LOOKBACK_DAYS} days + indicator warm-up)")
