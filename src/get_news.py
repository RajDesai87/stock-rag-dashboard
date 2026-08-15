import os
import sys
import requests
import pandas as pd
from datetime import date, timedelta
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
try:
    from config import LOOKBACK_DAYS, TICKER_COMPANY_MAP
except ImportError:
    from src.config import LOOKBACK_DAYS, TICKER_COMPANY_MAP

load_dotenv()
API_KEY = os.getenv("NEWSAPI_KEY")

def fetch_news(query, from_date, to_date):
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": from_date,
        "to": to_date,
        "language": "en",
        "sortBy": "publishedAt",
        "apiKey": API_KEY,
        "pageSize": 100,
    }
    r = requests.get(url, params=params)
    return r.json().get("articles", [])

today = date.today()
from_date = (today - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
to_date = today.strftime("%Y-%m-%d")

all_articles = []
for ticker, company_name in TICKER_COMPANY_MAP.items():
    articles = fetch_news(company_name, from_date, to_date)
    for a in articles:
        a["ticker"] = ticker
    all_articles.extend(articles)

pd.DataFrame(all_articles).to_csv("data/raw/news_raw.csv", index=False)