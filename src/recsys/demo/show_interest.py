import sys, pandas as pd
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest

USAGE = "Usage: PYTHONPATH=src python -m recsys.demo.show_interest <csv_path> <post_id>"

if len(sys.argv) < 3:
    print(USAGE); sys.exit(1)

csv_path, post_id = sys.argv[1], sys.argv[2]

df = pd.read_csv(csv_path)
req = {"post_id","timestamp"}
if not req.issubset(df.columns):
    raise SystemExit(f"CSV must have columns: {sorted(req)}")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
df = df.dropna(subset=["timestamp"])
row = df[df["post_id"] == post_id]
if row.empty:
    raise SystemExit(f"post_id not found: {post_id}")
row = row.iloc[0]

likes_col  = "likes_count"  if "likes_count"  in df.columns else None
shares_col = "shares_count" if "shares_count" in df.columns else None
likes_p95  = float(df[likes_col].quantile(0.95))  if likes_col  else 2000.0
shares_p95 = float(df[shares_col].quantile(0.95)) if shares_col else 2000.0

max_ts    = df["timestamp"].max()
age_hours = (max_ts - pd.to_datetime(row["timestamp"], utc=True)).total_seconds()/3600.0
age_p95   = float(((max_ts - df["timestamp"]).dt.total_seconds()/3600.0).quantile(0.95)) or 72.0

raw = {
    "dwell_s": 0.0,
    "likes": float(row.get(likes_col, 0) or 0.0),
    "shares": float(row.get(shares_col, 0) or 0.0),
    "age_hours": age_hours,
    "session_depth": 1.0,
}
z = normalize(raw, max_likes=likes_p95 or 1.0, max_shares=shares_p95 or 1.0, max_age_hours=age_p95)
F = fuzzify(z)
interest = infer_interest(F)

print(f"[scale] max_likes(p95)={likes_p95:.1f}  max_shares(p95)={shares_p95:.1f}  max_age_hours(p95)={age_p95:.1f}")
print("Normalized:", {k: round(v,3) for k,v in z.items()})
print("MF highs:", {k: round(F[k]['high'],3) for k in F})
print(f"Interest({post_id}) = {interest:.3f}")
