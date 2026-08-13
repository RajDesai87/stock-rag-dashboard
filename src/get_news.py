# #Kaggle historical financial news dataset (for a longer backtest window): 
# # Search Kaggle for "financial news headlines" or "stock news dataset" — several have 
# #  2-5+ years of headlines pre-scraped and ready to filter by ticker/company name.
# # This is genuinely the faster path if you want a longer backtest, since you skip API rate 
# #  limits entirely.
# import requests
# import pandas as pd
# import os
# from datetime import date, timedelta
# from dotenv import load_dotenv

# load_dotenv()
# API_KEY = os.getenv("NEWSAPI_KEY")

# def fetch_news(query, from_date, to_date):
#     url = "https://newsapi.org/v2/everything"
#     params = {
#         "q": query,
#         "from": from_date,
#         "to": to_date,
#         "language": "en",
#         "sortBy": "publishedAt",
#         "apiKey": API_KEY,
#         "pageSize": 100,
#     }
#     r = requests.get(url, params=params)
#     return r.json().get("articles", [])

# today = date.today()
# from_date = (today - timedelta(days=30)).strftime("%Y-%m-%d")
# to_date = today.strftime("%Y-%m-%d")

# tickers = {"AAPL": "Apple", "TSLA": "Tesla", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMZN": "Amazon"}
# all_articles = []
# for ticker, company_name in tickers.items():
#     articles = fetch_news(company_name, from_date, to_date)
#     for a in articles:
#         a["ticker"] = ticker
#     all_articles.extend(articles)

# pd.DataFrame(all_articles).to_csv("data/raw/news_raw.csv", index=False)