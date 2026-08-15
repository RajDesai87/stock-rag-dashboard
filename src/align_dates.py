import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
try:
    from config import TICKERS
except ImportError:
    from src.config import TICKERS

news = pd.read_csv("data/processed/news_deduped.csv", parse_dates=["publishedAt"])

# Build UNION of trading days across all ticker price files
all_dates = set()
for ticker in TICKERS:
    price_file = f"data/raw/{ticker}_prices.csv"
    if os.path.exists(price_file):
        pdf = pd.read_csv(price_file, parse_dates=["Date"])
        all_dates.update(pdf["Date"].dt.date.tolist())

trading_days = sorted(list(all_dates))
print(f"Constructed trading day calendar from union of price files: {len(trading_days)} total trading days.")

def next_trading_day(pub_date):
    pub_date = pub_date.date()
    for day in trading_days:
        if day >= pub_date:
            return day
    return None  # no future trading day found (edge case, drop these rows)

news["trading_date"] = news["publishedAt"].apply(next_trading_day)
news = news.dropna(subset=["trading_date"])
news.to_csv("data/processed/news_aligned.csv", index=False)
print(f"Aligned: {len(news)} news items saved to data/processed/news_aligned.csv")