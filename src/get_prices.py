# #NewsAPI (good for recent/live data going forward)
# import yfinance as yf
# import pandas as pd
# tickers = ["AAPL", "TSLA", "MSFT", "NVDA", "AMZN"]

# for ticker in tickers:
#     df = yf.download(ticker, period="1y", interval="1d")
#     df.to_csv(f"data/raw/{ticker}_prices.csv")
#     print(f"Saved {ticker}: {len(df)} rows")