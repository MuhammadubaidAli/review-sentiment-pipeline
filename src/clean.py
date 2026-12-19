import re
import pandas as pd
from pathlib import Path
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english")) - {"not", "no", "nor"}  # negation rakhna zaroori hai

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)            # HTML tags
    text = re.sub(r"http\S+", " ", text)          # URLs
    text = re.sub(r"[^a-z\s]", " ", text)         # numbers, punctuation
    words = [w for w in text.split() if w not in STOP]
    return " ".join(words)

def clean(raw_path: str, out_path="data/curated/reviews.parquet"):
    df = pd.read_csv(raw_path)

    # data quality
    df = df.dropna(subset=["Text", "Score"])
    df = df.drop_duplicates(subset=["UserId", "ProductId", "Time", "Text"])
    df = df[df["Score"] != 3].copy()
    df["label"] = (df["Score"] >= 4).astype(int)

    df["clean_text"] = df["Text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]

    df["review_date"] = pd.to_datetime(df["Time"], unit="s")
    df = df[["Id", "review_date", "Score", "label", "Text", "clean_text"]]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df):,} rows to {out_path}")
    return out_path

if __name__ == "__main__":
    from ingest import ingest
    clean(ingest())