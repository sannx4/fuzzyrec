from __future__ import annotations
import pandas as pd
from pathlib import Path

def load_events(path: str | Path) -> pd.DataFrame:
    """
    Load raw events from CSV.
    Expected columns (for our synthetic dataset):
    user_id, item_id, ts, event_type, dwell_s, like, share, comment_count
    """
    return pd.read_csv(path)
