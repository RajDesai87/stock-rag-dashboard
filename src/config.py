"""
Shared configuration constants across the stock sentiment RAG & ML pipeline.
"""

LOOKBACK_DAYS = 30

TICKERS = ["AAPL", "TSLA", "MSFT", "NVDA", "AMZN"]

TICKER_COMPANY_MAP = {
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon"
}
