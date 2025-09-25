from __future__ import annotations
import pandas as pd

def sessionize(df: pd.DataFrame, gap_minutes: int = 30) -> pd.DataFrame:
    """
    Create session_id and session_depth per user based on inactivity gaps.
    """
    if "user_id" not in df.columns or "timestamp" not in df.columns:
        raise ValueError("user_id and timestamp required for sessionization")

    df = df.sort_values(["user_id", "timestamp"]).copy()
    gap = pd.Timedelta(minutes=gap_minutes)

    # mark new sessions
    df["new_session"] = (df.groupby("user_id")["timestamp"].diff() > gap).fillna(True)
    df["session_id"] = df.groupby("user_id")["new_session"].cumsum()

    # depth inside session
    df["session_depth"] = df.groupby(["user_id", "session_id"]).cumcount() + 1

    return df.drop(columns=["new_session"])
