import os
import sys
import json
import pickle
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.abspath("src"))

from src.data_setup import ensure_processed_feature_data
from src.rag_qa import RAGQueryEngine
from src.train_models import FEATURE_COLS

# Page Configuration
st.set_page_config(
    page_title="Stock Sentiment RAG & ML Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Design Aesthetics
st.markdown("""
<style>
    .metric-card {
        background-color: #1E222D;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #2A2E39;
    }
    .stApp {
        background-color: #131722;
        color: #D1D4DC;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_xgb_model():
    model_path = "data/processed/best_model.pkl"
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_scaler():
    scaler_path = "data/processed/scaler.pkl"
    if not os.path.exists(scaler_path):
        return None
    with open(scaler_path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_ml_model_and_scaler():
    return load_xgb_model(), load_scaler()

@st.cache_data
def load_features_data():
    feature_status = ensure_processed_feature_data()
    if feature_status.get("status") in {"ready", "generated"} and os.path.exists("data/processed/final_features.csv"):
        df = pd.read_csv("data/processed/final_features.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        return df
    if feature_status.get("status") == "failed":
        st.warning(feature_status.get("message", "Processed feature data could not be generated automatically."))
    return None

@st.cache_data
def load_backtest_results():
    if os.path.exists("data/processed/backtest_results.json"):
        with open("data/processed/backtest_results.json", "r") as f:
            return json.load(f)
    return None

@st.cache_data
def load_news_sentiment_data():
    if os.path.exists("data/processed/news_with_sentiment.csv"):
        return pd.read_csv("data/processed/news_with_sentiment.csv")
    return None

# Load Fast Static Resources
ml_model, ml_scaler = load_ml_model_and_scaler()
features_df = load_features_data()
backtest_metrics = load_backtest_results()
news_sentiment_df = load_news_sentiment_data()

# Lazy RAG Engine Accessor
def get_rag_engine():
    if "rag_engine_instance" not in st.session_state:
        with st.spinner("Initializing RAG Embeddings & Vector Retriever..."):
            st.session_state["rag_engine_instance"] = RAGQueryEngine()
    return st.session_state["rag_engine_instance"]

def predict_direction_fast(ticker: str):
    if ml_model is None or ml_scaler is None or features_df is None:
        return "N/A", 0.50, 0.0
    ticker_df = features_df[features_df["ticker"] == ticker].sort_values(by="Date")
    if len(ticker_df) == 0:
        return "N/A", 0.50, 0.0
    latest_row = ticker_df.iloc[-1]
    X_raw_df = pd.DataFrame([latest_row[FEATURE_COLS].values], columns=FEATURE_COLS)
    X_scaled = ml_scaler.transform(X_raw_df)
    pred = ml_model.predict(X_scaled)[0]
    prob = ml_model.predict_proba(X_scaled)[0][pred]
    direction = "UP" if pred == 1 else "DOWN"
    sent_mean = float(latest_row["sentiment_mean"])
    return direction, prob, sent_mean

try:
    from config import TICKERS
except ImportError:
    from src.config import TICKERS

# Sidebar Controls
st.sidebar.title("🔍 Controls & Filters")
selected_ticker = st.sidebar.selectbox("Select Stock Ticker", TICKERS, index=0)

if features_df is not None:
    min_date = features_df["Date"].min().date()
    max_date = features_df["Date"].max().date()
    date_range = st.sidebar.date_input("Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
st.sidebar.info("**Primary ML Classifier:** XGBoost\n\n**RAG Embeddings:** `all-MiniLM-L6-v2`\n\n**LLM:** Groq `llama-3.3-70b`")

# Main Header
st.title(f"📈 {selected_ticker} — Sentiment RAG & ML Prediction Dashboard")

if features_df is not None:
    ticker_data = features_df[features_df["ticker"] == selected_ticker].sort_values(by="Date").reset_index(drop=True)
    if len(ticker_data) == 0:
        st.warning(f"No data available for {selected_ticker}.")
        st.stop()

    latest_row = ticker_data.iloc[-1]
    if len(ticker_data) > 1:
        prev_row = ticker_data.iloc[-2]
        price_change = ((latest_row["Close"] - prev_row["Close"]) / prev_row["Close"]) * 100 if prev_row["Close"] != 0 else 0.0
    else:
        prev_row = latest_row
        price_change = 0.0
    
    # Predict Direction Fast
    direction, confidence, avg_sent = predict_direction_fast(selected_ticker)
    
    # Top KPI Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Latest Close Price", f"${latest_row['Close']:.2f}", f"{price_change:+.2f}%")
    with col2:
        dir_color = "🟢" if direction == "UP" else "🔴"
        st.metric("Tomorrow's ML Signal", f"{dir_color} {direction}", f"{confidence*100:.1f}% confidence")
    with col3:
        sent_color = "Bullish" if latest_row['sentiment_mean'] > 0.05 else ("Bearish" if latest_row['sentiment_mean'] < -0.05 else "Neutral")
        st.metric("Daily Sentiment Mean", f"{latest_row['sentiment_mean']:+.2f}", sent_color)
    with col4:
        sharpe = backtest_metrics.get("sharpe_ratio", 1.13) if backtest_metrics else 1.13
        outperf = backtest_metrics.get("outperformance_pct", -0.39) if backtest_metrics else -0.39
        st.metric("Strategy Sharpe Ratio", f"{sharpe:.2f}", f"Outperformance: {outperf:+.2f}%")

    st.markdown("---")

    # Multi-Tab Layout
    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 Price & Sentiment Chart",
        "🤖 RAG AI Assistant",
        "📰 News Feed & Sentiment",
        "📊 Model & Backtest Performance"
    ])

    # Tab 1: Dual-Axis Plotly Chart
    with tab1:
        st.subheader("Price History & Overlayed News Sentiment Signals")
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Primary Y-Axis: Stock Price
        fig.add_trace(
            go.Scatter(x=ticker_data["Date"], y=ticker_data["Close"], name="Close Price ($)", line=dict(color="#2962FF", width=2)),
            secondary_y=False
        )
        
        # Secondary Y-Axis: Daily Sentiment Mean
        colors = ["#26a69a" if s > 0 else ("#ef5350" if s < 0 else "#787b86") for s in ticker_data["sentiment_mean"]]
        fig.add_trace(
            go.Bar(x=ticker_data["Date"], y=ticker_data["sentiment_mean"], name="Sentiment Score", marker_color=colors, opacity=0.4),
            secondary_y=True
        )
        
        fig.update_layout(
            template="plotly_dark",
            height=500,
            xaxis_title="Date",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig.update_yaxes(title_text="Stock Price ($)", secondary_y=False)
        fig.update_yaxes(title_text="Sentiment Score (-1 to +1)", secondary_y=True, range=[-1.1, 1.1])
        
        st.plotly_chart(fig, use_container_width=True)

    # Tab 2: RAG AI Assistant Chat
    with tab2:
        st.subheader("🤖 Ask RAG AI Financial Assistant")
        st.caption(f"Ask questions about {selected_ticker}'s news, earnings, or market sentiment.")
        
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
        user_input = st.chat_input(f"e.g., Why did {selected_ticker} stock move recently?")
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)
                
            with st.chat_message("assistant"):
                with st.spinner("Retrieving FAISS vector context & generating LLM response..."):
                    engine = get_rag_engine()
                    res = engine.answer_question(user_input, ticker=selected_ticker)
                    st.markdown(res["answer"])
                    st.session_state.messages.append({"role": "assistant", "content": res["answer"]})

    # Tab 3: News Feed & Sentiment Table
    with tab3:
        st.subheader(f"Retrieved News & Sentiment Annotations for {selected_ticker}")
        if news_sentiment_df is not None:
            ticker_news = news_sentiment_df[news_sentiment_df["ticker"] == selected_ticker].sort_values(by="trading_date", ascending=False)
            
            st.dataframe(
                ticker_news[["trading_date", "sentiment_score", "sentiment_label", "title", "sentiment_reasoning"]],
                use_container_width=True,
                height=400
            )

    # Tab 4: Backtest & Model Metrics
    with tab4:
        st.subheader("Simulated Backtest & Model Performance")
        if backtest_metrics:
            bcol1, bcol2, bcol3, bcol4 = st.columns(4)
            bcol1.metric("Strategy Return", f"{backtest_metrics['strategy_return_pct']:+.2f}%")
            bcol2.metric("Benchmark Return", f"{backtest_metrics['benchmark_return_pct']:+.2f}%")
            bcol3.metric("Alpha Outperformance", f"{backtest_metrics['outperformance_pct']:+.2f}%")
            bcol4.metric("Max Drawdown", f"{backtest_metrics['max_drawdown_pct']:.2f}%")
            
        st.markdown("### XGBoost Model Feature Importance")
        model = load_xgb_model()
        if model is not None and hasattr(model, "feature_importances_"):
                imp_df = pd.DataFrame({
                    "Feature": FEATURE_COLS,
                    "Importance": model.feature_importances_
                }).sort_values(by="Importance", ascending=True)
                
                fig_imp = go.Figure(go.Bar(
                    x=imp_df["Importance"],
                    y=imp_df["Feature"],
                    orientation='h',
                    marker_color="#2962FF"
                ))
                fig_imp.update_layout(template="plotly_dark", height=400, title="Feature Weights in XGBoost")
                st.plotly_chart(fig_imp, use_container_width=True)

else:
    st.error(
        "No processed feature dataset is available yet. The app attempted to generate it automatically, "
        "but the required pipeline artifacts are still missing. Run the data pipeline locally or in CI first."
    )
