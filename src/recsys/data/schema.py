from __future__ import annotations
import pandas as pd

REQUIRED_COLS = ["post_id", "timestamp", "user_id", "likes_count", "shares_count", "comments_count", "impressions"]

def validate_events_schema(df: pd.DataFrame) -> dict:
    report = {"ok": True, "errors": []}

    # Required columns
    for col in REQUIRED_COLS:
        if col not in df.columns:
            report["ok"] = False
            report["errors"].append(f"Missing required: {col}")

    # Uniqueness check
    if {"post_id", "user_id", "timestamp"}.issubset(df.columns):
        dupes = df.duplicated(subset=["user_id", "post_id", "timestamp"]).sum()
        if dupes > 0:
            report["ok"] = False
            report["errors"].append(f"{dupes} duplicate user-post-time rows")

    # Non-negatives
    for col in ["likes_count", "shares_count", "comments_count", "impressions"]:
        if col in df.columns and (df[col] < 0).any():
            report["ok"] = False
            report["errors"].append(f"Negative values in {col}")

    # Timestamp type
    if "timestamp" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        report["ok"] = False
        report["errors"].append("timestamp not datetime64")

    return report
