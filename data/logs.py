# src/recsys/data/logs.py
from __future__ import annotations
import os, pandas as pd
from datetime import datetime
from pathlib import Path

LOG_PATH = Path("data/user_engagement.csv")

def init_log_file() -> None:
    """Ensure the log file exists with correct columns."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not LOG_PATH.exists():
        pd.DataFrame(
            columns=["timestamp", "user_id", "post_id", "dwell_time_sec", "liked", "saved"]
        ).to_csv(LOG_PATH, index=False)
        print(f"[logs] Created new engagement log at {LOG_PATH}")

def append_dwell_event(
    user_id: str,
    post_id: str,
    dwell_time_sec: float,
    liked: bool = False,
    saved: bool = False,
) -> None:
    """
    Append a single engagement event to the log.
    Includes dwell time and optional like/save feedback.
    """
    init_log_file()
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user_id,
        "post_id": post_id,
        "dwell_time_sec": round(float(dwell_time_sec), 2),
        "liked": int(bool(liked)),
        "saved": int(bool(saved)),
    }
    df = pd.DataFrame([entry])
    df.to_csv(LOG_PATH, mode="a", header=False, index=False)
    print(f"[logs] Recorded engagement: {entry}")

def load_logs() -> pd.DataFrame:
    """Load all recorded engagement logs."""
    init_log_file()
    return pd.read_csv(LOG_PATH)
