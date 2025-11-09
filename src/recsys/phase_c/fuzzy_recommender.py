import numpy as np
import pandas as pd
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, post_vector, cosine

# ----------------------------------------------------------
# Build user vector from session logs
# ----------------------------------------------------------
def build_user_vector(session_df):
    """
    Build user embedding using all watched videos in a session.
    """
    user_vec = np.zeros(6)
    for _, row in session_df.iterrows():
        raw = {
            "dwell_s": row.get("dwell_time_sec", 0),
            "likes": row.get("liked", 0),
            "shares": row.get("saved", 0),
            "age_hours": 6,
            "session_depth": 3
        }
        z = normalize(raw)
        F = fuzzify(z)
        interest = infer_interest(F)
        post_vec = np.array([
            F["dwell"]["high"],
            F["recency"]["high"],
            F["shares"]["high"],
            F["likes"]["high"],
            F["session_depth"]["high"],
            interest
        ])
        # update rule: moving average
        user_vec = 0.85 * user_vec + 0.15 * post_vec
    return user_vec

# ----------------------------------------------------------
# Compute recommendations
# ----------------------------------------------------------
def recommend_videos(user_vec, catalog_df, top_n=5):
    """
    Recommend videos from catalog based on cosine similarity × fuzzy_score.
    """
    results = []
    for _, row in catalog_df.iterrows():
        raw = {
            "dwell_s": row.get("dwell_time_sec", 0),
            "likes": row.get("liked", 0),
            "shares": row.get("saved", 0),
            "age_hours": 6,
            "session_depth": 3
        }
        z = normalize(raw)
        F = fuzzify(z)
        interest = infer_interest(F)
        post_vec = np.array([
            F["dwell"]["high"],
            F["recency"]["high"],
            F["shares"]["high"],
            F["likes"]["high"],
            F["session_depth"]["high"],
            interest
        ])
        sim = cosine(user_vec, post_vec)
        rank_score = sim * interest  # combine fuzzy interest × similarity
        results.append({
            "video_id": row.get("video_id", row.get("post_id", "")),
            "title": row.get("title", ""),
            "similarity": round(sim, 3),
            "fuzzy_interest": round(interest, 3),
            "rank_score": round(rank_score, 3)
        })

    df_rec = pd.DataFrame(results).sort_values("rank_score", ascending=False)
    return df_rec.head(top_n)
