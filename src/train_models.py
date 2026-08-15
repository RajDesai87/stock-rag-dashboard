import os
import json
import pickle
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

FEATURE_COLS = [
    "sentiment_mean", "sentiment_std", "article_count", "net_sentiment_ratio", "has_news",
    "return_1d", "ma5_ratio", "ma20_ratio", "rsi_14", "volume_change", "volatility_5d"
]
TARGET_COL = "target_direction"

def time_based_split(df, train_ratio=0.8):
    """Splits dataframe into train and test sets per ticker chronologically."""
    train_chunks = []
    test_chunks = []
    
    for ticker, group in df.groupby("ticker"):
        group = group.sort_values(by="Date").reset_index(drop=True)
        split_idx = int(len(group) * train_ratio)
        
        train_chunks.append(group.iloc[:split_idx])
        test_chunks.append(group.iloc[split_idx:])
        
    train_df = pd.concat(train_chunks, ignore_index=True)
    test_df = pd.concat(test_chunks, ignore_index=True)
    return train_df, test_df

def evaluate_model(model, X_test, y_test, name="Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5
    
    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc
    }

def train_and_evaluate_all():
    feature_csv = "data/processed/final_features.csv"
    if not os.path.exists(feature_csv):
        print(f"[ERROR] Feature matrix {feature_csv} does not exist.")
        return
        
    df = pd.read_csv(feature_csv)
    print(f"Loaded feature matrix: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 1. Chronological Split
    train_df, test_df = time_based_split(df, train_ratio=0.8)
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)}")
    
    X_train_raw = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    
    X_test_raw = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]
    
    # 2. Scale Features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    # Save Scaler
    with open("data/processed/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
        
    results = []
    
    # 3. Model 0: Majority Class Baseline
    majority_pred = np.ones(len(y_test))
    acc_base = accuracy_score(y_test, majority_pred)
    results.append({
        "Model": "Baseline (Always UP)",
        "Accuracy": acc_base,
        "Precision": precision_score(y_test, majority_pred, zero_division=0),
        "Recall": 1.0,
        "F1-Score": f1_score(y_test, majority_pred, zero_division=0),
        "ROC-AUC": 0.5
    })
    
    # 4. Model 1: Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    results.append(evaluate_model(lr, X_test, y_test, "Logistic Regression"))
    
    # 5. Model 2: Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    results.append(evaluate_model(rf, X_test, y_test, "Random Forest"))
    
    # 6. Model 3: XGBoost
    xgb = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    xgb.fit(X_train, y_train)
    results.append(evaluate_model(xgb, X_test, y_test, "XGBoost"))
    
    # Summary Table
    res_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)
    print("\n" + "="*65)
    print("DAY 6 MODEL PERFORMANCE COMPARISON (TEST SET)")
    print("="*65)
    print(res_df.to_string(index=False))
    
    # Save Best Model (XGBoost / Top accuracy)
    best_model_name = res_df.iloc[0]["Model"]
    model_map = {"Logistic Regression": lr, "Random Forest": rf, "XGBoost": xgb}
    best_model = model_map.get(best_model_name, xgb)
    
    best_model_path = "data/processed/best_model.pkl"
    with open(best_model_path, "wb") as f:
        pickle.dump(best_model, f)
    print(f"\n[SUCCESS] Saved best model ({best_model_name}) to {best_model_path}")
    
    # Save metrics JSON
    with open("data/processed/model_metrics.json", "w") as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    train_and_evaluate_all()
