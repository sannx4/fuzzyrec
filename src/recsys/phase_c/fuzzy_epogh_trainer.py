# ============================================================
# 🧩 Fuzzy Epoch Trainer — updates the user’s Fuzzy Brain
# ============================================================

from __future__ import annotations
import os, pandas as pd
from recsys.phase_c.fuzzy_profile import load_profile, save_profile
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest

def compute_session_fuzzy_score(df: pd.DataFrame) -> float:
    """
    Compute mean fuzzy interest score for a session DataFrame.
    Uses fuzzy logic on dwell time, likes, saves.
    """
    scores = []
    for _, row in df.iterrows():
        raw = {
            "dwell_s": row.get("dwell_time_sec", 0),
            "likes": row.get("liked", 0),
            "shares": row.get("saved", 0),
            "age_hours": 6,          # placeholder for recency
            "session_depth": 3,
        }
        z = normalize(raw)
        F = fuzzify(z)
        score = infer_interest(F)
        scores.append(score)
    return sum(scores) / len(scores) if scores else 0.0


def update_fuzzy_brain(user_id: str, session_path: str) -> dict:
    """
    Update the fuzzy profile after a session (epoch).
    Reads the session CSV, computes fuzzy score, and updates memory.
    """
    if not os.path.exists(session_path):
        raise FileNotFoundError(f"Session file not found: {session_path}")

    df = pd.read_csv(session_path)
    if df.empty:
        print(f"[fuzzy_epoch] No data in {session_path}")
        return

    avg_score = compute_session_fuzzy_score(df)
    profile = load_profile(user_id)

    # epoch reward computation
    prev_interest = profile["avg_interest"]
    epochs = profile["epochs"] + 1
    reward = avg_score - prev_interest

    # weighted update (EMA-style)
    alpha = 0.6
    new_interest = round(alpha * avg_score + (1 - alpha) * prev_interest, 3)

    # update fields
    profile["avg_interest"] = new_interest
    profile["epochs"] = epochs
    profile["last_epoch_reward"] = round(reward, 3)
    profile["history"].append(
        {
            "epoch": epochs,
            "session": os.path.basename(session_path),
            "avg_score": round(avg_score, 3),
            "reward": round(reward, 3),
        }
    )

    save_profile(user_id, profile)
    print(f"[fuzzy_epoch] Epoch {epochs} trained — interest={new_interest} reward={reward:+.3f}")
    return profile


if __name__ == "__main__":
    # quick test example
    user = "u1"
    session_csv = "data/sessions/session_2025-11-05_01-26-01.csv"  # change to your latest session file
    updated_profile = update_fuzzy_brain(user, session_csv)
    print(updated_profile)
