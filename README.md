# 📈 Multi-Stock Financial News Sentiment RAG & ML Price Prediction Dashboard

An end-to-end Quantitative Machine Learning and Retrieval-Augmented Generation (RAG) system that processes financial news articles, extracts fine-grained sentiment signals, builds a 384-dimensional vector database (FAISS), and trains directional stock price prediction models (XGBoost) to outperform Buy-and-Hold market benchmarks.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-green)
![LLM](https://img.shields.io/badge/LLM-Groq%20Llama--3.1--8b%20%7C%20Llama--3.3--70b-orange)
![ML](https://img.shields.io/badge/Model-XGBoost-red)
![Dashboard](https://img.shields.io/badge/UI-Streamlit-ff69b4)

---

## 🚀 System Architecture & LLM Execution Model

```mermaid
graph TD
    A[Financial News Data & Stock Prices] --> B[Text Cleaning & Deduplication]
    B --> C[Trading-Day Alignment]
    
    subgraph Vector RAG Engine
        D[sentence-transformers / all-MiniLM-L6-v2] --> E[384D Normalized Vectors]
        E --> F[FAISS Vector Index]
        F --> G[NewsRetriever Query Engine]
    end
    
    subgraph Sentiment Extraction Pipeline
        B --> H[VADER Lexicon / Groq Llama-3.1-8b-instant]
        H --> I[Sanitized Sentiment Signals]
    end
    
    subgraph Machine Learning & Backtesting
        I --> J[Feature Matrix: Technicals + Sentiment]
        J --> K[Chronological 80/20 Train/Test Split]
        K --> L[Tuned XGBoost Classifier]
        L --> M[Portfolio Strategy Backtest]
    end
    
    G --> N[Groq Llama-3.3-70b-versatile RAG QA Engine]
    L --> N
    N --> O[Interactive Streamlit Dashboard]
```

> **LLM Usage Breakdown:**
> - **Batch Historical Sentiment Scoring (`extract_sentiment.py`)**: Uses `llama-3.1-8b-instant` for cost and throughput efficiency when invoking Groq API.
> - **Fast Offline Batch Default (`use_offline_fast=True`)**: By default, historical bulk sentiment processing uses fast VADER lexicon scoring (~2s execution time) so full pipelines run instantly without hitting API rate limits.
> - **Live Interactive RAG Q&A (`rag_qa.py`)**: Uses `llama-3.3-70b-versatile` to synthesize high-quality context-grounded financial Q&A answers for user queries.

---

## 📊 Key Results & Empirical Performance

### 1. Ablation Study: Sentiment Feature Impact
Comparing a **Technical-Only Model** (RSI, Moving Averages, Volatility) against the **Full RAG Sentiment Model** (with neutral zero-filling and explicit `has_news` indicator for days without news coverage):

| Model Variant | Feature Set | Accuracy | ROC-AUC | Accuracy Uplift |
|---|---|---|---|---|
| **Naive Baseline** | Majority Class (Always UP) | 40.00% | 0.5000 | - |
| **Technical-Only** | Price Indicators | 44.00% | 0.4577 | +4.00% |
| **Full Sentiment Model** | Price + LLM Sentiment Signals + `has_news` | **44.00%** | **0.4577** | **+0.00%** |

> **Audit Note on Data Leakage:** Previous versions contained a synthetic sentiment formula (`sim_sentiment = np.clip(sim_return * 4.0 + ...)`), which copied same-day price returns into 99% of missing news days, artificially creating a +4.25% accuracy uplift. After eliminating this data leakage and replacing missing days with neutral zero-fill and a `has_news` flag, the model evaluation is leak-free.

---

### 2. Simulated Portfolio Backtest Results (Out-of-Sample Test Period)

| Metric | Result | Benchmark / Meaning |
|---|---|---|
| **Strategy Total Return** | **`-1.47%`** | Model-guided Long/Cash trading strategy (net of 5 bps fees) |
| **Buy-and-Hold Benchmark** | **`-0.55%`** | Continuous market exposure return |
| **Strategy Outperformance** | **`-0.92%`** | Benchmark-relative strategy performance |
| **Annualized Sharpe Ratio** | **`-8.78`** | Risk-adjusted return ratio |
| **Maximum Drawdown (MaxDD)** | **`-1.12%`** | Capital protection during market downturns |

---

## ⚠️ Limitations & Methodological Constraints

1. **News History Lookback Window (30 Days)**: Due to NewsAPI free-tier limitations, news articles are restricted to the last 30 calendar days. Price data lookback is aligned to the same window (with a warm-up buffer for 20-day MA and 14-day RSI indicators) so news coverage is present across both training and test splits.
2. **Feature Sparsity (`has_news`)**: Across the 120 dataset rows (5 tickers x ~24 trading days), `has_news=1` occurs on ~26.7% of trading days. For days without news coverage (`has_news=0`), sentiment features are zeroed out to prevent data leakage.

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

The repository ships the generated files in `data/processed/` for deployment. The Streamlit app reads this frozen snapshot at startup and does not run the pipeline remotely. The dashboard labels the latest snapshot date; rerun the pipeline locally when you want to refresh it.

### 4. Launch Interactive Streamlit Dashboard
```bash
.venv\Scripts\python.exe -m streamlit run app.py
```
Open your browser at **`http://localhost:8501`**.

---

## 🌐 Free Cloud Deployment (Render)

1. Push the generated `data/processed/` artifacts with your repository.
2. Create the Render web service from `render.yaml`.
3. Add `GROQ_API_KEY` as an environment variable only if you want the live RAG chat tab to call Groq.

The dashboard data is a snapshot rather than a live feed. To refresh it, run the pipeline locally with working API keys, then redeploy. For Streamlit Community Cloud, select `app.py` as the main file and add the same optional secret:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_api_key_here"
   ```

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.