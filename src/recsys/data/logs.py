from __future__ import annotations
import os
import pandas as pd
from datetime import datetime
from pathlib import Path

# Global persistent log
LOG_PATH = Path("data/user_engagement.csv")
# Folder for session-based experiments
SESSION_DIR = Path("data/sessions")

def init_log_file() -> None:
    """Ensure the main global log file exists."""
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
    """Append one engagement event globally."""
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
    """Load the main engagement log."""
    init_log_file()
    return pd.read_csv(LOG_PATH)

# -------------------------------
# 🚀 NEW SESSION-BASED FUNCTIONS
# -------------------------------
def create_new_session() -> Path:
    """
    Create a new per-session log file in data/sessions/.
    Returns the path to the CSV.
    """
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    session_path = SESSION_DIR / f"session_{ts}.csv"
    df = pd.DataFrame(
        columns=[
            "timestamp",
            "query",
            "video_id",
            "title",
            "dwell_time_sec",
            "liked",
            "saved",
        ]
    )
    df.to_csv(session_path, index=False)
    print(f"[session] New session log created at {session_path}")
    return session_path

def append_event(
    session_path: str | Path,
    query: str,
    video_id: str,
    title: str,
    dwell_time_sec: float = 0.0,
    liked: int = 0,
    saved: int = 0,
) -> None:
    """
    Append an event into the current session log file.
    Logs query, dwell time, like/save flags.
    """
    entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "video_id": video_id,
        "title": title,
        "dwell_time_sec": round(float(dwell_time_sec), 2),
        "liked": int(liked),
        "saved": int(saved),
    }
    df = pd.DataFrame([entry])
    df.to_csv(session_path, mode="a", header=False, index=False)
    print(f"[session] Logged: {entry}")
