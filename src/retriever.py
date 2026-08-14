import pickle
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

class NewsRetriever:
    def __init__(self, index_path="data/processed/news_index.faiss", metadata_path="data/processed/news_metadata.pkl"):
        print("Initializing NewsRetriever...")
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def retrieve(self, query: str, ticker: str = None, start_date: str = None, end_date: str = None, top_k: int = 5):
        # 1. Encode query vector & normalize
        query_vector = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)
        
        # 2. Fetch extra candidates to account for filtering drops
        fetch_k = min(top_k * 10, self.index.ntotal)
        scores, indices = self.index.search(query_vector.astype(np.float32), fetch_k)
        
        results = []
        scores = scores[0]
        indices = indices[0]
        
        # 3. Filter results by metadata
        for score, idx in zip(scores, indices):
            if idx == -1:
                continue
            row = self.metadata.iloc[idx].to_dict()
            
            # Apply Ticker Filter
            if ticker and row["ticker"].upper() != ticker.upper():
                continue
                
            # Apply Date Range Filters (trading_date: YYYY-MM-DD)
            trade_date = str(row["trading_date"])
            if start_date and trade_date < start_date:
                continue
            if end_date and trade_date > end_date:
                continue
                
            row["similarity_score"] = float(score)
            results.append(row)
            
            if len(results) >= top_k:
                break
                
        return pd.DataFrame(results)

if __name__ == "__main__":
    retriever = NewsRetriever()
    res = retriever.retrieve("iPhone market demand and production", ticker="AAPL", top_k=3)
    print(res[["ticker", "trading_date", "similarity_score", "title"]])
