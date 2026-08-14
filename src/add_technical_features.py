import pandas as pd

stocks = ["AAPL_prices.csv", "TSLA_prices.csv", "MSFT_prices.csv", "NVDA_prices.csv", "AMZN_prices.csv"]
for stock in stocks:
    df = pd.read_csv("data/raw/"+stock, parse_dates=["Date"])

    df["return_1d"] = df["Close"].pct_change()     # returns single day percentage change
    df["ma_5"] = df["Close"].rolling(5).mean()     # moving average of 5 days(1 Week)
    df["ma_20"] = df["Close"].rolling(20).mean()    # moving average of 20 days(1 Month)
    df["volume_change"] = df["Volume"].pct_change()     # percentage change in volume for single day

    # simple RSI (14-day)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss
    filename = stock.replace(".csv", "_features.csv")
    df["rsi_14"] = 100 - (100 / (1 + rs))       # rsi>70 means overbought, rsi<30 means oversold
    df.to_csv("data/processed/" + filename, index=False)
    print(f"Features added: saved data/processed/{filename}")
