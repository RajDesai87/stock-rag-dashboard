import os
import sys
import time
import subprocess

def run_step(script_name, description):
    print("\n" + "="*70)
    print(f"STEP: {description} ({script_name})")
    print("="*70)
    t0 = time.time()
    
    script_path = os.path.join("src", script_name)
    if not os.path.exists(script_path):
        print(f"[ERROR] Script {script_path} not found!")
        return False
        
    cmd = [sys.executable, script_path]
    res = subprocess.run(cmd)
    
    elapsed = time.time() - t0
    if res.returncode == 0:
        print(f"[SUCCESS] {script_name} completed in {elapsed:.2f} seconds.")
        return True
    else:
        print(f"[FAILED] {script_name} failed with exit code {res.returncode}.")
        return False

def run_pipeline():
    print("\n" + "="*70)
    print("STARTING END-TO-END STOCK SENTIMENT RAG & ML PIPELINE")
    print("="*70)
    
    steps = [
        ("get_prices.py", "Download Historical Stock Prices"),
        ("get_news.py", "Download Financial News Articles"),
        ("clean_news.py", "Clean News & Deduplicate Content"),
        ("align_dates.py", "Align News Timestamps to Trading Days"),
        ("add_technical_features.py", "Compute Technical Indicators (RSI, MA, Volatility)"),
        ("build_vector_store.py", "Generate 384D Embeddings & Build FAISS Vector Store"),
        ("extract_sentiment.py", "Extract Sentiment Scores via LLM / Lexicon"),
        ("create_features.py", "Merge Daily Technicals & Aggregate Sentiment Features"),
        ("train_models.py", "Chronological ML Model Training (Baseline, RF, XGBoost)"),
        ("backtest.py", "Ablation Study & Simulated Portfolio Backtesting"),
        ("test_rag_qa.py", "Test RAG Query Interface & Citation Synthesis")
    ]
    
    start_total = time.time()
    success_count = 0
    
    for script, desc in steps:
        if run_step(script, desc):
            success_count += 1
        else:
            print(f"\n[CRITICAL] Pipeline halted at {script}.")
            break
            
    total_time = time.time() - start_total
    print("\n" + "="*70)
    print(f"PIPELINE SUMMARY: {success_count}/{len(steps)} Steps Passed in {total_time:.2f} seconds.")
    print("="*70)

if __name__ == "__main__":
    run_pipeline()
