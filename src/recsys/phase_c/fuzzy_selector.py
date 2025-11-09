# ============================================================
# 🧠 Fuzzy Selector — Adaptive Recommendation Engine
# ============================================================

from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
from datetime import datetime

from recsys.data.youtube_fetch import fetch_youtube_videos
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, cosine
from recsys.phase_c.fuzzy_profile import load_profile

# ============================================================
# ⚙️ Parameters
# ============================================================

PROFILE_PATH = "data/fuzzy_profiles/u1_profile.json"
RECOMMEND_OUT = "data/recommendations"
os.makedirs(RECOMMEND_OUT, exist_ok=True)

# ============================================================
# 🧩 Load Fuzzy Brain
# ============================================================

def get_user_vector(profile: dict) -> np.ndarray:
    """Compute a soft user interest vector from profile history."""
    if not profile.get("history"):
        return np.zeros(6)
    interests = [h["fuzzy_score"] for h in profile["history"]]
    mean_interest = np.mean(interests)

    # Simple representation [dwell, recency, shares, likes, session_depth, interest]
    # We weight interest more since fuzzy brain is emotion-heavy
    vec = np.array([0.5, 0.4, 0.3, 0.3, 0.2, mean_interest])
    return vec / np.linalg.norm(vec)

# ============================================================
# 🧮 Compute Fuzzy Vector for Each New Video
# ============================================================

def compute_video_vector(video_row: dict) -> np.ndarray:
    raw = {
        "dwell_s": np.random.uniform(5, 20),   # pseudo dwell baseline for new unseen content
        "likes": np.random.randint(0, 2),
        "shares": np.random.randint(0, 2),
        "age_hours": np.random.uniform(1, 48),
        "session_depth": np.random.randint(1, 5),
    }
    z = normalize(raw)
    F = fuzzify(z)
    interest = infer_interest(F)
    return np.array([
        F["dwell"]["high"],
        F["recency"]["high"],
        F["shares"]["high"],
        F["likes"]["high"],
        F["session_depth"]["high"],
        interest
    ])

# ============================================================
# 🧠 Generate Personalized Recommendations
# ============================================================

def recommend_from_query(query="AI technology", user_id="u1", max_results=10):
    """Fetch new videos and rank them based on fuzzy similarity."""
    profile = load_profile(user_id)
    user_vec = get_user_vector(profile)
    df = fetch_youtube_videos(query, max_results=max_results)

    scores, reasons = [], []

    for _, row in df.iterrows():
        v_vec = compute_video_vector(row)
        sim = cosine(user_vec, v_vec)
        fuzz = v_vec[-1]
        score = round(0.6 * fuzz + 0.4 * sim, 3)  # hybrid weight between fuzzy interest & similarity

        reason = (
            f"Similarity={sim:.2f}, FuzzyInterest={fuzz:.2f} → Score={score:.2f}"
        )

        scores.append(score)
        reasons.append(reason)

    df["fuzzy_relevance"] = scores
    df["explanation"] = reasons
    df = df.sort_values("fuzzy_relevance", ascending=False).reset_index(drop=True)

    # Save results
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = os.path.join(RECOMMEND_OUT, f"recs_{user_id}_{query}_{ts}.csv")
    df.to_csv(out_path, index=False)

    print(f"[fuzzy_selector] Saved ranked recommendations → {out_path}")
    print(df[["title", "fuzzy_relevance"]].head(10))
    return df

# ============================================================
# 🧪 Test Run
# ============================================================

if __name__ == "__main__":
    recs = recommend_from_query("AI Technology", "u1", max_results=10)
    print("\nTop Recommendations:\n", recs[["title", "fuzzy_relevance", "explanation"]].head(5))
