import pandas as pd
import re

df = pd.read_csv("data/raw/news_raw.csv")

def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r"<[^>]+>", "", text)          # strip HTML tags
    text = re.sub(r"http\S+", "", text)           # strip URLs
    text = re.sub(r"\s+", " ", text).strip()      # normalize whitespace
    return text

df["title"] = df["title"].apply(clean_text)
df["description"] = df["description"].apply(clean_text)
df["content"] = df["content"].apply(clean_text)

df["full_text"] = df["title"] + ". " + df["description"].fillna("")

df = df[df["full_text"].str.len() > 30]

print(f"Cleaned: {len(df)} articles remain")

# exact duplicates
df = df.drop_duplicates(subset=["full_text"])

# near-duplicates (same story, slightly reworded titles across outlets)
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(df["title"].tolist())

# simple approach: cluster titles that are >95% cosine similar within the same day+ticker
# keep only the first occurrence in each near-duplicate cluster
from sklearn.metrics.pairwise import cosine_similarity

keep_mask = np.ones(len(df), dtype=bool)
for ticker in df["ticker"].unique():
    idx = df[df["ticker"] == ticker].index.tolist()
    sub_emb = embeddings[[df.index.get_loc(i) for i in idx]]
    sims = cosine_similarity(sub_emb)
    seen = set()
    for i in range(len(idx)):
        if i in seen:
            continue
        for j in range(i + 1, len(idx)):
            if sims[i, j] > 0.95:
                keep_mask[df.index.get_loc(idx[j])] = False
                seen.add(j)

df = df[keep_mask]
df.to_csv("data/processed/news_deduped.csv", index=False)
print(f"Deduplicated: {len(df)} unique articles saved to data/processed/news_deduped.csv")