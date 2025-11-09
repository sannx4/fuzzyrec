# src/recsys/phase_c/hybrid_recommender.py
from __future__ import annotations
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from recsys.phase_b.fuzzy_pipeline import compute_fuzzy_scores
from recsys.phase_c.context_vector import build_topic_vectors, get_similar_posts

FUZZY_PATH = Path("data/fuzzy_scores.csv")
META_PATH = Path("data/content_meta.csv")
TOPIC_VEC_PATH = Path("artifacts/topic_vectors.pkl")

def _load_topic_vectors():
    if not TOPIC_VEC_PATH.exists():
        print("[hybrid] No topic vectors found — rebuilding...")
        df = pd.read_csv(META_PATH)
        build_topic_vectors(df, text_col="hashtags")
    with open(TOPIC_VEC_PATH, "rb") as f:
        return pickle.load(f)

def hybrid_score(fuzzy_score: float, sim_score: float, w_fuzzy: float = 0.6, w_sim: float = 0.4) -> float:
    """Weighted combination of fuzzy and similarity scores."""
    return round(w_fuzzy * fuzzy_score + w_sim * sim_score, 3)

def recommend_next(user_id: str, top_n: int = 3):
    """Produce top-N hybrid recommendations with explanation text."""
    if not FUZZY_PATH.exists():
        print("[hybrid] No fuzzy scores yet — computing fresh ones.")
        compute_fuzzy_scores()

    df_fuzzy = pd.read_csv(FUZZY_PATH)
    df_meta = pd.read_csv(META_PATH)
    topic_vectors = _load_topic_vectors()

    # find user’s latest watched post
    last_row = df_fuzzy[df_fuzzy["user_id"] == user_id].sort_values("timestamp").iloc[-1]
    last_post = last_row["post_id"]
    last_interest = last_row["fuzzy_score"]

    similar_posts = get_similar_posts(last_post, top_n=10)

    results = []
    for pid, sim in similar_posts:
        if pid == last_post:
            continue
        meta = df_meta[df_meta["post_id"] == pid].iloc[0]
        fuzzy_entry = df_fuzzy[df_fuzzy["post_id"] == pid]
        f_score = fuzzy_entry["fuzzy_score"].mean() if not fuzzy_entry.empty else 0.3
        hybrid = hybrid_score(f_score, sim)
        results.append({
            "post_id": pid,
            "title": meta.get("title", ""),
            "hashtags": meta.get("hashtags", ""),
            "hybrid_score": hybrid,
            "reason": f"Similarity={round(sim,2)}, Engagement={round(f_score,2)} → Weighted={hybrid}"
        })

    df_out = pd.DataFrame(results).sort_values("hybrid_score", ascending=False).head(top_n)
    print(f"[hybrid] Top {top_n} recommendations for user {user_id}:")
    print(df_out[["post_id", "hybrid_score", "reason"]])
    return df_out

if __name__ == "__main__":
    recommend_next("u1", top_n=3)
