from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split

def split_events(
    df: pd.DataFrame,
    seed: int = 42,
    test_size: float = 0.15,
    val_size: float = 0.15,
):
    """
    Deterministic split into train/val/test.
    - If 'timestamp' exists and is datetime => time-ordered split
    - Else => random split with fixed seed
    Returns: (train_df, val_df, test_df)
    """
    df = df.copy()

    # Time-aware split if possible
    if "timestamp" in df.columns and pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df = df.sort_values("timestamp").reset_index(drop=True)
        n = len(df)
        n_test = int(n * test_size)
        n_val  = int(n * val_size)

        train = df.iloc[: n - (n_test + n_val)]
        val   = df.iloc[n - (n_test + n_val) : n - n_test]
        test  = df.iloc[n - n_test :]

        return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

    # Fallback: random split
    train, temp = train_test_split(df, test_size=(test_size + val_size), random_state=seed)
    rel_val = val_size / (test_size + val_size)
    val, test = train_test_split(temp, test_size=(1 - rel_val), random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
