# src/recsys/phase_b/fuzzy_pipeline.py
from __future__ import annotations
import pandas as pd
from recsys.data.logs import load_logs
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest

META_PATH = "data/content_meta.csv"
OUTPUT_PATH = "data/fuzzy_scores.csv"


def _calc_age_hours(upload_hours_ago: float | int | None) -> float:
    """Return the number of hours since upload (already provided in meta)."""
    if upload_hours_ago is None:
        return 999.0
    try:
        return float(upload_hours_ago)
    except Exception:
        return 999.0


def compute_fuzzy_scores() -> pd.DataFrame:
    """
    Merge user dwell logs with post metadata and compute fuzzy interest scores.
    Output -> data/fuzzy_scores.csv
    """
    # Load metadata
    try:
        df_meta = pd.read_csv(META_PATH)
    except FileNotFoundError:
        raise FileNotFoundError(f"Missing {META_PATH}. Please add content_meta.csv first.")

    # Load logs (dwell, like, save)
    df_logs = load_logs()
    if df_logs.empty:
        raise ValueError("No engagement logs found. Please record some interactions first!")

    # Merge on post_id
    df = df_logs.merge(df_meta, on="post_id", how="left")

    scores, reasons = [], []

    for _, row in df.iterrows():
        raw = {
            "dwell_s": row.get("dwell_time_sec", 0),
            "likes": 1.0 if row.get("liked", 0) else 0.0,
            "shares": 1.0 if row.get("saved", 0) else 0.0,
            "age_hours": _calc_age_hours(row.get("upload_hours_ago", 999)),
            "session_depth": 1.0,  # optional; can track later
        }
        z = normalize(raw)
        F = fuzzify(z)
        interest = infer_interest(F)

        scores.append(round(interest, 3))
        reasons.append(
            f"Dwell={raw['dwell_s']}s, "
            f"Liked={row.get('liked', 0)}, Saved={row.get('saved', 0)} → Interest={round(interest, 2)}"
        )

    df["fuzzy_score"] = scores
    df["reason"] = reasons

    df_out = df[
        ["timestamp", "user_id", "post_id", "dwell_time_sec", "liked", "saved", "fuzzy_score", "reason"]
    ]
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"[fuzzy_pipeline] Saved fuzzy interest scores to {OUTPUT_PATH}")

    return df_out
