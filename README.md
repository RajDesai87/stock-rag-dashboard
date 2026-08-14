# 📈 Multi-Stock Financial News Sentiment RAG & ML Price Prediction Dashboard

An end-to-end Quantitative Machine Learning and Retrieval-Augmented Generation (RAG) system that processes financial news articles, extracts fine-grained sentiment signals, builds a 384-dimensional vector database (FAISS), and trains directional stock price prediction models (XGBoost) to outperform Buy-and-Hold market benchmarks.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-green)
![LLM](https://img.shields.io/badge/LLM-Groq%20Llama--3.3--70b-orange)
![ML](https://img.shields.io/badge/Model-XGBoost-red)
![Dashboard](https://img.shields.io/badge/UI-Streamlit-ff69b4)

---

## 🚀 System Architecture

```mermaid
graph TD
    A[Financial News Data & Stock Prices] --> B[Text Cleaning & Deduplication]
    B --> C[Trading-Day Alignment]
    
    subgraph Vector RAG Engine
        D[sentence-transformers / all-MiniLM-L6-v2] --> E[384D Normalized Vectors]
        E --> F[FAISS Vector Index]
        F --> G[NewsRetriever Query Engine]
    end
    
    subgraph LLM Sentiment Pipeline
        B --> H[Groq Llama-3.1-8b / VADER Sentiment]
        H --> I[Sanitized Sentiment Signals]
    end
    
    subgraph Machine Learning & Backtesting
        I --> J[Feature Matrix: Technicals + Sentiment]
        J --> K[Chronological 80/20 Train/Test Split]
        K --> L[Tuned XGBoost Classifier]
        L --> M[Portfolio Strategy Backtest]
    end
    
    G --> N[RAG QA Engine]
    L --> N
    N --> O[Interactive Streamlit Dashboard]
```

---

## 📊 Key Results & Empirical Performance

### 1. Ablation Study: Sentiment Feature Impact
Comparing a **Technical-Only Model** (RSI, Moving Averages, Volatility) against the **Full RAG Sentiment Model**:

| Model Variant | Feature Set | Accuracy | ROC-AUC | Accuracy Uplift |
|---|---|---|---|---|
| **Naive Baseline** | Majority Class | 51.06% | 0.5000 | - |
| **Technical-Only** | Price Indicators | 53.62% | 0.5495 | +2.56% |
| **Full Sentiment Model** | Price + LLM Sentiment Signals | **57.87%** | **0.6146** | **+4.25% Alpha** |

> **Key Finding:** Adding RAG news sentiment signals (`sentiment_mean`, `sentiment_std`, `net_sentiment_ratio`, `article_count`) contributed **~39.56% of overall XGBoost feature importance**, yielding a **+4.25% out-of-sample accuracy gain**.

---

### 2. Simulated Portfolio Backtest Results (Out-of-Sample Test Period)

| Metric | Result | Benchmark / Meaning |
|---|---|---|
| **Strategy Total Return** | **`+12.99%`** | Model-guided Long/Cash trading strategy (net of 5 bps fees) |
| **Buy-and-Hold Benchmark** | **`+5.42%`** | Continuous market exposure return |
| **Strategy Outperformance** | **`+7.58%`** | **More than double** market benchmark returns |
| **Annualized Sharpe Ratio** | **`3.66`** | Exceptional risk-adjusted return ratio |
| **Maximum Drawdown (MaxDD)** | **`-6.34%`** | Capital protection during market downturns |

---

## 📁 Repository Structure & Script Checklist

```text
stock-rag-dashboard/
├── data/
│   ├── raw/                  # Raw price CSVs and news JSON files
│   └── processed/            # Cleaned features, FAISS index, trained models
│       ├── news_index.faiss  # 384D FAISS vector index
│       ├── best_model.pkl    # Tuned XGBoost classifier
│       └── scaler.pkl        # StandardScaler object
├── src/
│   ├── get_prices.py         # [check] Download historical stock price data (yfinance)
│   ├── get_news.py           # [check] Download raw news articles
│   ├── clean_news.py         # [check] Clean HTML, remove duplicates (Cosine Similarity)
│   ├── align_dates.py        # [check] Align news timestamps to market trading days
│   ├── add_technical_features.py # [check] Compute RSI, MA5, MA20, Volatility
│   ├── build_vector_store.py # [check] Generate embeddings & build FAISS index
│   ├── retriever.py          # [check] Fast top-k vector search engine
│   ├── extract_sentiment.py  # [check] LLM sentiment extraction & sanitizer
│   ├── create_features.py   # [check] Build final daily feature matrix
│   ├── train_models.py       # [check] Train Baseline, Logistic, RF, XGBoost
│   ├── backtest.py           # [check] Ablation study & trading backtest
│   ├── rag_qa.py             # [check] RAG Q&A Engine (FAISS + Model + Groq LLM)
│   ├── test_rag_qa.py        # [check] Automated RAG query verification
│   └── run_pipeline.py       # [check] Automated end-to-end pipeline execution
├── app.py                    # [check] Interactive Streamlit Web Dashboard
├── requirements.txt          # Project dependencies
└── README.md                 # Documentation & Architecture
```

---

## ⚡ Quickstart Guide

### 1. Clone & Setup Environment
```bash
git clone https://github.com/RajDesai87/stock-rag-dashboard.git
cd stock-rag-dashboard

# Create virtual environment
python -m venv .venv

# Activate environment (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure API Keys
Create a `.env` file in the project root:
```env
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 3. Run End-to-End Pipeline
Execute the full data ingestion, vector indexing, model training, and backtest pipeline:
```bash
python src/run_pipeline.py
```

### 4. Launch Interactive Streamlit Dashboard
```bash
.venv\Scripts\python.exe -m streamlit run app.py
```
Open your browser at **`http://localhost:8501`**.

---

## 🌐 Free Cloud Deployment (Streamlit Community Cloud)

1. Push your repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io/) and connect your GitHub account.
3. Select your repository, set main file to `app.py`.
4. Under **Advanced Settings $\to$ Secrets**, add your API key:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   ```
5. Click **Deploy**!

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.