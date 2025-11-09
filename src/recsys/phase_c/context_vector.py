# src/recsys/phase_c/context_vector.py
from __future__ import annotations
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from pathlib import Path

MODEL_PATH = Path("artifacts/topic_vectors.pkl")

def build_topic_vectors(df: pd.DataFrame, text_col: str = "hashtags") -> None:
    """
    Build TF-IDF embeddings for video text/hashtags and save them for reuse.
    """
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    matrix = vectorizer.fit_transform(df[text_col].fillna(""))
    data = {"matrix": matrix, "vectorizer": vectorizer, "ids": df["post_id"].tolist()}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(data, f)
    print(f"[context_vector] Saved topic vectors for {len(df)} posts at {MODEL_PATH}")

def get_similarity(post_id_a: str, post_id_b: str) -> float:
    """
    Compute cosine similarity between two posts' topic vectors.
    """
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    matrix = data["matrix"]
    ids = data["ids"]
    if post_id_a not in ids or post_id_b not in ids:
        return 0.0
    idx_a, idx_b = ids.index(post_id_a), ids.index(post_id_b)
    sim = cosine_similarity(matrix[idx_a], matrix[idx_b])[0][0]
    return round(float(sim), 4)

def get_similar_posts(post_id: str, top_n: int = 5) -> list[tuple[str, float]]:
    """
    Return top-N similar posts to a given post_id.
    """
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    matrix = data["matrix"]
    ids = data["ids"]
    if post_id not in ids:
        return []
    idx = ids.index(post_id)
    sims = cosine_similarity(matrix[idx], matrix)[0]
    pairs = list(zip(ids, sims))
    pairs = sorted(pairs, key=lambda x: -x[1])
    return [(pid, round(score, 4)) for pid, score in pairs[1:top_n + 1]]
