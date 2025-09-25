from __future__ import annotations
import pandas as pd

def split_per_user_time_aware(df: pd.DataFrame, test_size=0.15, val_size=0.15):
    """
    Per-user time-aware split: ensures each user's val/test events are AFTER their train events.
    """
    if "timestamp" not in df.columns:
        raise ValueError("timestamp required for strict split")

    df = df.copy().sort_values(["user_id", "timestamp"])
    train_parts, val_parts, test_parts = [], [], []

    for uid, g in df.groupby("user_id"):
        n = len(g)
        n_test = int(n * test_size)
        n_val = int(n * val_size)
        train = g.iloc[: n - (n_test + n_val)]
        val   = g.iloc[n - (n_test + n_val) : n - n_test]
        test  = g.iloc[n - n_test :]
        train_parts.append(train)
        val_parts.append(val)
        test_parts.append(test)

    return (
        pd.concat(train_parts).reset_index(drop=True),
        pd.concat(val_parts).reset_index(drop=True),
        pd.concat(test_parts).reset_index(drop=True),
    )
