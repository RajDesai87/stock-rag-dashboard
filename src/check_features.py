import pandas as pd

def inspect_features(filepath="data/processed/final_features.csv"):
    df = pd.read_csv(filepath)
    
    print("\n" + "="*60)
    print("DAY 5 FEATURE MATRIX SANITY CHECK")
    print("="*60)
    
    print(f"\nTotal Dataset Shape: {df.shape} (Rows, Columns)")
    print(f"Tickers Included: {df['ticker'].unique().tolist()}")
    print(f"Date Range: {df['Date'].min()} to {df['Date'].max()}")
    
    print("\n--- Target Direction Distribution (UP=1, DOWN=0) ---")
    counts = df["target_direction"].value_counts()
    percentages = df["target_direction"].value_counts(normalize=True) * 100
    for label, count in counts.items():
        name = "UP (1)" if label == 1 else "DOWN (0)"
        print(f"  {name}: {count} days ({percentages[label]:.2f}%)")
        
    print("\n--- Feature Correlation with Target Direction ---")
    feature_cols = [
        "sentiment_mean", "sentiment_std", "article_count", "net_sentiment_ratio",
        "return_1d", "ma5_ratio", "ma20_ratio", "rsi_14", "volume_change", "volatility_5d"
    ]
    
    correlations = df[feature_cols].apply(lambda col: col.corr(df["target_direction"]))
    corr_df = pd.DataFrame({"Pearson Correlation": correlations}).sort_values(by="Pearson Correlation", ascending=False)
    print(corr_df)
    
    print("\n--- Feature Summary Statistics ---")
    print(df[feature_cols].describe().T[["mean", "std", "min", "50%", "max"]])

if __name__ == "__main__":
    inspect_features()
