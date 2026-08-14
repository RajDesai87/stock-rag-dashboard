import os
import json
import pickle
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
from train_models import time_based_split, FEATURE_COLS, TARGET_COL

TECHNICAL_COLS = ["return_1d", "ma5_ratio", "ma20_ratio", "rsi_14", "volume_change", "volatility_5d"]

def run_ablation_study(df):
    """Compares Technical-Only model vs Full Model (Technical + Sentiment)."""
    train_df, test_df = time_based_split(df, train_ratio=0.8)
    
    # 1. Scale Features
    scaler_full = StandardScaler()
    X_train_full = scaler_full.fit_transform(train_df[FEATURE_COLS])
    X_test_full = scaler_full.transform(test_df[FEATURE_COLS])
    y_train, y_test = train_df[TARGET_COL], test_df[TARGET_COL]
    
    scaler_tech = StandardScaler()
    X_train_tech = scaler_tech.fit_transform(train_df[TECHNICAL_COLS])
    X_test_tech = scaler_tech.transform(test_df[TECHNICAL_COLS])
    
    # 2. Train Technical-Only XGBoost
    xgb_tech = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42, eval_metric="logloss")
    xgb_tech.fit(X_train_tech, y_train)
    acc_tech = accuracy_score(y_test, xgb_tech.predict(X_test_tech))
    auc_tech = roc_auc_score(y_test, xgb_tech.predict_proba(X_test_tech)[:, 1])
    
    # 3. Train Full Model (Technical + Sentiment)
    xgb_full = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42, eval_metric="logloss")
    xgb_full.fit(X_train_full, y_train)
    acc_full = accuracy_score(y_test, xgb_full.predict(X_test_full))
    auc_full = roc_auc_score(y_test, xgb_full.predict_proba(X_test_full)[:, 1])
    
    print("\n" + "="*60)
    print("ABLATION STUDY: TECHNICAL-ONLY VS FULL SENTIMENT MODEL")
    print("="*60)
    print(f"Technical-Only Model Accuracy: {acc_tech*100:.2f}% | ROC-AUC: {auc_tech:.4f}")
    print(f"Full Sentiment Model Accuracy:  {acc_full*100:.2f}% | ROC-AUC: {auc_full:.4f}")
    print(f"RAG Sentiment Uplift:          +{(acc_full - acc_tech)*100:.2f}% Accuracy")
    
    return xgb_full, scaler_full, test_df

def tune_xgboost(train_df):
    """Hyperparameter tuning using RandomizedSearchCV."""
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURE_COLS])
    y_train = train_df[TARGET_COL]
    
    param_dist = {
        "n_estimators": [50, 100, 150],
        "max_depth": [3, 4, 5],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9]
    }
    
    search = RandomizedSearchCV(
        XGBClassifier(random_state=42, eval_metric="logloss"),
        param_distributions=param_dist,
        n_iter=10,
        cv=3,
        scoring="accuracy",
        random_state=42
    )
    search.fit(X_train, y_train)
    print(f"\n[TUNING] Best Hyperparameters: {search.best_params_}")
    return search.best_estimator_

def execute_backtest(test_df, model, scaler, fee_per_trade=0.0005):
    """Simulates trading strategy backtest over test set."""
    test_df = test_df.copy().sort_values(by=["ticker", "Date"]).reset_index(drop=True)
    X_test = scaler.transform(test_df[FEATURE_COLS])
    
    test_df["pred_direction"] = model.predict(X_test)
    test_df["pred_prob"] = model.predict_proba(X_test)[:, 1]
    
    # Strategy Return: Next-day return if pred=1, else 0 (Cash)
    test_df["strategy_raw_return"] = np.where(test_df["pred_direction"] == 1, test_df["next_day_return"], 0.0)
    
    # Account for trade position changes (transaction fee)
    test_df["trade_executed"] = (test_df["pred_direction"] != test_df.groupby("ticker")["pred_direction"].shift(1)).astype(int)
    test_df["strategy_net_return"] = test_df["strategy_raw_return"] - (test_df["trade_executed"] * fee_per_trade)
    
    # Portfolio Aggregation
    portfolio_daily = test_df.groupby("Date")[["next_day_return", "strategy_net_return"]].mean().reset_index()
    
    # Cumulative Growth
    portfolio_daily["benchmark_cum"] = (1 + portfolio_daily["next_day_return"]).cumprod() - 1
    portfolio_daily["strategy_cum"] = (1 + portfolio_daily["strategy_net_return"]).cumprod() - 1
    
    # Metrics Calculation
    bench_total_ret = portfolio_daily["benchmark_cum"].iloc[-1] * 100
    strat_total_ret = portfolio_daily["strategy_cum"].iloc[-1] * 100
    
    strat_daily_rets = portfolio_daily["strategy_net_return"]
    sharpe_ratio = (strat_daily_rets.mean() / (strat_daily_rets.std() + 1e-8)) * np.sqrt(252)
    
    # Max Drawdown
    equity_curve = (1 + portfolio_daily["strategy_net_return"]).cumprod()
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_drawdown = drawdown.min() * 100
    
    print("\n" + "="*60)
    print("SIMULATED TRADING BACKTEST RESULTS (TEST SET)")
    print("="*60)
    print(f"Benchmark Buy-and-Hold Return:  {bench_total_ret:+.2f}%")
    print(f"Model Trading Strategy Return: {strat_total_ret:+.2f}%")
    print(f"Strategy Outperformance:       {strat_total_ret - bench_total_ret:+.2f}%")
    print(f"Annualized Sharpe Ratio:        {sharpe_ratio:.2f}")
    print(f"Maximum Drawdown (MaxDD):      {max_drawdown:.2f}%")
    print("="*60)
    
    results = {
        "benchmark_return_pct": bench_total_ret,
        "strategy_return_pct": strat_total_ret,
        "outperformance_pct": strat_total_ret - bench_total_ret,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown
    }
    
    with open("data/processed/backtest_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    return portfolio_daily

def run_full_day7_pipeline():
    df = pd.read_csv("data/processed/final_features.csv")
    train_df, test_df = time_based_split(df, train_ratio=0.8)
    
    # 1. Ablation Study
    model_full, scaler, test_df = run_ablation_study(df)
    
    # 2. Hyperparameter Tuning
    best_tuned_model = tune_xgboost(train_df)
    
    # Save Tuned Model
    with open("data/processed/best_model.pkl", "wb") as f:
        pickle.dump(best_tuned_model, f)
        
    # 3. Execute Backtest
    execute_backtest(test_df, best_tuned_model, scaler)

if __name__ == "__main__":
    run_full_day7_pipeline()
