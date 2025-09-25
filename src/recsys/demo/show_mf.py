import sys, os, pandas as pd
from recsys.phase_b.fuzzy_core import normalize, fuzzify

USAGE = "Usage: PYTHONPATH=src python -m recsys.demo.show_mf <csv_path> <post_id>"

if len(sys.argv) < 3:
    print(USAGE); sys.exit(1)

csv_path = sys.argv[1]
post_id  = sys.argv[2]

df = pd.read_csv(csv_path)
if "timestamp" not in df.columns or "post_id" not in df.columns:
    raise SystemExit("CSV must have columns: post_id, timestamp (plus likes/shares).")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
df = df.dropna(subset=["timestamp"])
if df.empty:
    raise SystemExit("All timestamps are NaT after parsing. Check timestamp format.")

likes_col  = "likes_count"  if "likes_count"  in df.columns else None
shares_col = "shares_count" if "shares_count" in df.columns else None

likes_p95  = float(df[likes_col].quantile(0.95))  if likes_col  else 2000.0
shares_p95 = float(df[shares_col].quantile(0.95)) if shares_col else 2000.0

row = df[df["post_id"] == post_id]
if row.empty:
    raise SystemExit(f"post_id not found: {post_id}")
row = row.iloc[0]

max_ts    = df["timestamp"].max()
age_hours = (max_ts - pd.to_datetime(row["timestamp"], utc=True)).total_seconds() / 3600.0

raw = {
    "dwell_s": 0.0,  
    "likes": float(row.get(likes_col, 0) or 0.0),
    "shares": float(row.get(shares_col, 0) or 0.0),
    "age_hours": age_hours,
    "session_depth": 1.0,
}

z = normalize(raw, max_likes=likes_p95 or 1.0, max_shares=shares_p95 or 1.0)
F = fuzzify(z)

print(f"Using p95 scale → max_likes={likes_p95:.1f}, max_shares={shares_p95:.1f}")
print("Raw:", raw)
print("Normalized:", z)
print("Fuzzy memberships:")
for k in F:
    print(f"  {k:13s} low={F[k]['low']:.2f}  med={F[k]['med']:.2f}  high={F[k]['high']:.2f}")
