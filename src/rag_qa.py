import os
import sys
import pickle
import pandas as pd
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# Ensure src directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

try:
    from retriever import NewsRetriever
except ImportError:
    from src.retriever import NewsRetriever

try:
    from train_models import FEATURE_COLS
except ImportError:
    from src.train_models import FEATURE_COLS

load_dotenv()

SYSTEM_RAG_PROMPT = """You are an expert AI Financial Analyst explaining stock price movements.
Answer the user's question accurately using ONLY the provided retrieved news context and ML model prediction.

Guidelines:
1. CITE specific article titles, trading dates, and sentiment scores in your explanation.
2. Incorporate the ML model's directional prediction (UP or DOWN) and confidence percentage.
3. Keep the response concise, professional, and formatted in clean markdown bullet points.
4. If context is insufficient, state that clearly without hallucinating."""

TICKER_MAP = {
    "APPLE": "AAPL", "AAPL": "AAPL",
    "TESLA": "TSLA", "TSLA": "TSLA",
    "MICROSOFT": "MSFT", "MSFT": "MSFT",
    "NVIDIA": "NVDA", "NVDA": "NVDA",
    "AMAZON": "AMZN", "AMZN": "AMZN"
}

@st.cache_resource
def load_best_model_and_scaler():
    model = None
    scaler = None
    if os.path.exists("data/processed/best_model.pkl"):
        with open("data/processed/best_model.pkl", "rb") as f:
            model = pickle.load(f)
    if os.path.exists("data/processed/scaler.pkl"):
        with open("data/processed/scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
    return model, scaler

class RAGQueryEngine:
    def __init__(self):
        print("Initializing RAG Query Engine...")
        self.retriever = None  # Lazy load on first query
        
        # Load trained ML model & scaler once per app instance
        self.model, self.scaler = load_best_model_and_scaler()
                
        # Load feature matrix for latest stock features
        self.features_df = None
        if os.path.exists("data/processed/final_features.csv"):
            self.features_df = pd.read_csv("data/processed/final_features.csv")

    def detect_ticker(self, query: str) -> str:
        """Detect stock ticker from query string."""
        words = query.upper().replace("?", "").replace("!", "").split()
        for w in words:
            if w in TICKER_MAP:
                return TICKER_MAP[w]
        return "AAPL"  # Default fallback

    def get_model_prediction(self, ticker: str):
        """Fetches ML model prediction for latest trading date of ticker."""
        if self.model is None or self.scaler is None or self.features_df is None:
            return "N/A", 0.50, 0.0
            
        ticker_df = self.features_df[self.features_df["ticker"] == ticker].sort_values(by="Date")
        if len(ticker_df) == 0:
            return "N/A", 0.50, 0.0
            
        latest_row = ticker_df.iloc[-1]
        X_raw_df = pd.DataFrame([latest_row[FEATURE_COLS].values], columns=FEATURE_COLS)
        X_scaled = self.scaler.transform(X_raw_df)
        
        pred = self.model.predict(X_scaled)[0]
        prob = self.model.predict_proba(X_scaled)[0][pred]
        direction = "UP" if pred == 1 else "DOWN"
        sent_mean = float(latest_row["sentiment_mean"])
        
        return direction, prob, sent_mean

    def answer_question(self, query: str, ticker: str = None, top_k: int = 4):
        if not ticker:
            ticker = self.detect_ticker(query)
            
        # 1. Retrieve news articles (Lazy Load Retriever)
        if self.retriever is None:
            self.retriever = NewsRetriever()
            
        retrieved_df = self.retriever.retrieve(query, ticker=ticker, top_k=top_k)
        
        # 2. Get ML Model Prediction
        direction, confidence, avg_sentiment = self.get_model_prediction(ticker)
        
        # 3. Format Context Block
        context_lines = []
        if len(retrieved_df) > 0:
            for idx, row in retrieved_df.iterrows():
                sent_lbl = row.get("sentiment_label", "NEUTRAL") if pd.notna(row.get("sentiment_label")) else "NEUTRAL"
                sent_sc = float(row.get("sentiment_score", 0.0)) if pd.notna(row.get("sentiment_score")) else 0.0
                context_lines.append(
                    f"- [{row['trading_date']}] \"{row['title']}\" (Relevance: {row['similarity_score']:.2f}, Sentiment: {sent_lbl} {sent_sc:+.2f})\n  Summary: {row['chunk_text'][:250]}..."
                )
            context_text = "\n\n".join(context_lines)
        else:
            context_text = "No specific news articles retrieved for this query."
            
        user_prompt = f"""User Question: {query}
Target Ticker: {ticker}
ML Model Prediction: {direction} ({confidence*100:.1f}% confidence)
Average Sentiment Score: {avg_sentiment:.2f}

Retrieved News Context:
{context_text}"""

        # 4. Generate Answer via Groq LLM
        answer = self._generate_llm_response(user_prompt)
        
        return {
            "query": query,
            "ticker": ticker,
            "direction_prediction": direction,
            "confidence_pct": confidence * 100,
            "avg_sentiment": avg_sentiment,
            "retrieved_articles": retrieved_df,
            "answer": answer
        }

    def _generate_llm_response(self, user_prompt: str) -> str:
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key and groq_key != "your_key_here":
            try:
                from groq import Groq
                client = Groq(api_key=groq_key)
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    temperature=0.2,
                    max_tokens=500,
                    messages=[
                        {"role": "system", "content": SYSTEM_RAG_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ]
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"[WARNING] Groq RAG LLM call failed: {e}. Falling back to rule-based summary...")

        return "Groq API key not set or unavailable. Displaying retrieved news context directly."

if __name__ == "__main__":
    engine = RAGQueryEngine()
    result = engine.answer_question("Why did Apple stock fall?", ticker="AAPL")
    print(f"\n--- ANSWER ({result['ticker']}) ---")
    print(f"ML Direction Prediction: {result['direction_prediction']} ({result['confidence_pct']:.1f}% confidence)")
    print(result["answer"])
