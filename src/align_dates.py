import pandas as pd

news = pd.read_csv("data/processed/news_deduped.csv", parse_dates=["publishedAt"])
prices = pd.read_csv("data/raw/AAPL_prices.csv", parse_dates=["Date"])

trading_days = sorted(prices["Date"].dt.date.tolist())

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