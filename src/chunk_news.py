import pandas as pd

def chunk_text(text, max_words=150, overlap=30):
    words = text.split()
    if len(words) <= max_words:
        return [text]
    
    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += max_words - overlap
    return chunks

def process_and_chunk_news(input_csv="data/processed/news_with_sentiment.csv"):
    df = pd.read_csv(input_csv)
    
    chunked_rows = []
    for idx, row in df.iterrows():
        chunks = chunk_text(row["full_text"])
        for chunk_idx, chunk_content in enumerate(chunks):
            new_row = row.to_dict()
            new_row["chunk_id"] = f"{idx}_{chunk_idx}"
            new_row["chunk_text"] = chunk_content
            chunked_rows.append(new_row)
            
    chunked_df = pd.DataFrame(chunked_rows)
    print(f"Original articles: {len(df)} | Total chunks generated: {len(chunked_df)}")
    return chunked_df

if __name__ == "__main__":
    df_chunks = process_and_chunk_news()
