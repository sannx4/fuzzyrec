# ============================================================
# 🧠 Fuzzy Profile Memory — Per-User Persistent Learning Engine
# ============================================================

from __future__ import annotations
import os, json
from datetime import datetime
import numpy as np
import pandas as pd

from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest

# ============================================================
# 🗂️ Directories
# ============================================================

PROFILE_DIR = "data/fuzzy_profiles"
EPOCH_LOG_DIR = "data/fuzzy_epochs"
os.makedirs(PROFILE_DIR, exist_ok=True)
os.makedirs(EPOCH_LOG_DIR, exist_ok=True)

# ============================================================
# 🔹 Core Utilities: Path, Init, Load, Save
# ============================================================

def profile_path(user_id: str) -> str:
    """Return path to this user's fuzzy profile file."""
    return os.path.join(PROFILE_DIR, f"{user_id}_profile.json")


def init_profile(user_id: str) -> dict:
    """Initialize a new fuzzy profile if not already present."""
    profile = {
        "user_id": user_id,
        "created_at": datetime.now().isoformat(),
        "avg_interest": 0.0,            # cumulative fuzzy mean
        "epochs": 0,                    # number of learning cycles
        "last_epoch_reward": 0.0,       # difference from previous session
        "stability": 1.0,               # decay factor (confidence)
        "history": []                   # memory of previous interactions
    }
    save_profile(user_id, profile)
    print(f"[fuzzy_profile] Created new fuzzy profile → {profile_path(user_id)}")
    return profile


def load_profile(user_id: str) -> dict:
    """Load an existing profile or create a new one."""
    path = profile_path(user_id)
    if not os.path.exists(path):
        return init_profile(user_id)
    with open(path) as f:
        return json.load(f)


def save_profile(user_id: str, profile: dict) -> None:
    """Save the fuzzy profile back to disk."""
    with open(profile_path(user_id), "w") as f:
        json.dump(profile, f, indent=2)
    print(f"[fuzzy_profile] Updated fuzzy profile for {user_id}")


def reset_profile(user_id: str) -> None:
    """Delete and reset a fuzzy profile."""
    path = profile_path(user_id)
    if os.path.exists(path):
        os.remove(path)
        print(f"[fuzzy_profile] Reset fuzzy profile for {user_id}")

# ============================================================
# 🧠 Adaptive Learning from Session Logs
# ============================================================

def update_profile_from_sessions(df: pd.DataFrame, user_id: str = "u1") -> dict:
    """
    Update fuzzy profile using engagement logs from sessions.
    Each update represents an 'epoch' of reinforcement learning.
    """
    profile = load_profile(user_id)
    interests, history = [], []

    for _, row in df.iterrows():
        raw = {
            "dwell_s": row.get("dwell_time_sec", 0),
            "likes": row.get("liked", 0),
            "shares": row.get("saved", 0),
            "age_hours": 6,
            "session_depth": 3,
        }
        z = normalize(raw)
        F = fuzzify(z)
        score = infer_interest(F)
        interests.append(score)

        history.append({
            "title": row.get("title", ""),
            "query": row.get("query", ""),
            "fuzzy_score": round(score, 3),
            "timestamp": datetime.now().isoformat()
        })

    if not interests:
        print("[fuzzy_profile] Warning: No valid data to update.")
        return profile

    avg_interest = float(np.mean(interests))
    prev_avg = profile.get("avg_interest", 0.0)
    reward = round(avg_interest - prev_avg, 3)

    # Weighted moving average for stable learning
    alpha = 0.7  # learning rate
    profile["avg_interest"] = round(alpha * prev_avg + (1 - alpha) * avg_interest, 3)
    profile["epochs"] += 1
    profile["last_epoch_reward"] = reward
    profile["stability"] = round(max(0.1, min(1.0, profile["stability"] * (1 - abs(reward)))), 3)

    # Retain memory (limit size to avoid overflow)
    profile["history"].extend(history)
    profile["history"] = profile["history"][-50:]

    # Save main profile
    save_profile(user_id, profile)

    # Log this epoch to CSV (for plotting learning curve)
    epoch_file = os.path.join(EPOCH_LOG_DIR, f"{user_id}_epochs.csv")
    df_epoch = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(),
        "epoch": profile["epochs"],
        "avg_interest": profile["avg_interest"],
        "last_reward": reward,
        "stability": profile["stability"],
        "epoch_mean": avg_interest
    }])
    if os.path.exists(epoch_file):
        df_epoch.to_csv(epoch_file, mode="a", header=False, index=False)
    else:
        df_epoch.to_csv(epoch_file, index=False)

    print(f"[fuzzy_profile] Epoch {profile['epochs']} → Avg Interest: {avg_interest:.3f}, Δ={reward:+.3f}")
    return profile

# ============================================================
# 📊 Summary Helper
# ============================================================

def summarize_profile(profile: dict) -> dict:
    """Return key metrics for dashboard display."""
    return {
        "User ID": profile.get("user_id"),
        "Epochs": profile.get("epochs", 0),
        "Avg Interest": profile.get("avg_interest", 0.0),
        "Last Reward": profile.get("last_epoch_reward", 0.0),
        "Stability": profile.get("stability", 1.0),
        "Memory Size": len(profile.get("history", []))
    }

# ============================================================
# 🧪 Manual Test
# ============================================================

if __name__ == "__main__":
    test_df = pd.DataFrame([
        {"title": "AI Future", "dwell_time_sec": 12, "liked": 1, "saved": 0},
        {"title": "Neural Networks", "dwell_time_sec": 6, "liked": 0, "saved": 1},
    ])
    profile = update_profile_from_sessions(test_df, user_id="u1")
    print(json.dumps(summarize_profile(profile), indent=2))
