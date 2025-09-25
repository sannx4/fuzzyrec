from __future__ import annotations
import pandas as pd
import numpy as np

def clean_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extended cleaning & normalization.
    - Cast IDs to strings
    - Normalize categorical text
    - Ensure numeric fields are valid (>=0)
    - Clip outliers for stability
    - Log dropped rows and corrections
    """
    df = df.copy()
    n0 = len(df)

    # --- IDs ---
    for col in ["post_id", "user_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # --- Timestamp ---
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # --- Categorical text normalize ---
    for col in ["day_of_week", "platform", "topic_category", "sentiment_label", "emotion_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # --- Numeric sanity ---
    numeric_cols = [
        "likes_count", "shares_count", "comments_count", "impressions",
        "engagement_rate", "user_engagement_growth", "buzz_change_rate",
        "sentiment_score", "toxicity_score"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            df[col] = df[col].clip(lower=0)

            # simple outlier capping (winsorize at 99th percentile)
            upper = df[col].quantile(0.99)
            df[col] = np.minimum(df[col], upper)

    n1 = len(df.dropna())
    print(f"[clean] Started with {n0} rows → {n1} rows after cleaning")

    return df.dropna()
