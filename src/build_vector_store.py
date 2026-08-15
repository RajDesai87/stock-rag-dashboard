import pickle
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from chunk_news import process_and_chunk_news

INDEX_PATH = "data/processed/news_index.faiss"
METADATA_PATH = "data/processed/news_metadata.pkl"

def build_vector_store():
    # 1. Load and chunk news data
    df = process_and_chunk_news("data/processed/news_with_sentiment.csv")
    
    # 2. Load embedding model
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # 3. Embed text chunks in batches
    texts = df["chunk_text"].tolist()
    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    
    # 4. Normalize embeddings for Cosine Similarity via Inner Product (IP)
    faiss.normalize_L2(embeddings)
    
    # 5. Initialize FAISS index
    dimension = embeddings.shape[1]  # 384 dimensions
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))
    
    # 6. Save FAISS index binary
    faiss.write_index(index, INDEX_PATH)
    print(f"Saved FAISS index ({index.ntotal} vectors) to {INDEX_PATH}")
    
    # 7. Save metadata dataframe
    metadata = df[["chunk_id", "ticker", "trading_date", "title", "chunk_text", "source", "url", "publishedAt", "sentiment_score", "sentiment_label"]].copy()
    with open(METADATA_PATH, "wb") as f:
        pickle.dump(metadata, f)
    print(f"Saved metadata to {METADATA_PATH}")

if __name__ == "__main__":
    build_vector_store()
