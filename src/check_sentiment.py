import pandas as pd

def inspect_sentiment(filepath="data/processed/news_with_sentiment.csv"):
    df = pd.read_csv(filepath)
    
    print("\n" + "="*60)
    print("DAY 4 SENTIMENT DATASET SANITY CHECK")
    print("="*60)
    
    print(f"\nTotal Rows: {len(df)}")
    print(f"Null Sentiment Scores: {df['sentiment_score'].isna().sum()}")
    
    print("\n--- Sentiment Label Counts ---")
    print(df["sentiment_label"].value_counts())
    
    print("\n--- Sentiment Score Statistics ---")
    print(df["sentiment_score"].describe())
    
    print("\n--- Top 3 Most BULLISH Articles ---")
    top_bull = df.sort_values(by="sentiment_score", ascending=False).head(3)
    for _, row in top_bull.iterrows():
        print(f"[{row['ticker']}] Score: {row['sentiment_score']:.2f} | Title: {row['title'][:70]}...")
        if "sentiment_reasoning" in row:
            print(f"  Reason: {row['sentiment_reasoning']}\n")
        
    print("\n--- Top 3 Most BEARISH Articles ---")
    top_bear = df.sort_values(by="sentiment_score", ascending=True).head(3)
    for _, row in top_bear.iterrows():
        print(f"[{row['ticker']}] Score: {row['sentiment_score']:.2f} | Title: {row['title'][:70]}...")
        if "sentiment_reasoning" in row:
            print(f"  Reason: {row['sentiment_reasoning']}\n")

if __name__ == "__main__":
    inspect_sentiment()
