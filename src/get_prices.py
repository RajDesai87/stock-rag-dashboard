import yfinance as yf
import pandas as pd
tickers = ["AAPL", "TSLA", "MSFT", "NVDA", "AMZN"]

for ticker in tickers:
    df = yf.download(ticker, period="1y", interval="1d", multi_level_index=False)
    df.reset_index(inplace=True)
    df.to_csv(f"data/raw/{ticker}_prices.csv", index=False)
    print(f"Saved {ticker}: {len(df)} rows")
