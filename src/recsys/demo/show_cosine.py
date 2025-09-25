import sys, pandas as pd
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, post_vector, cosine

USAGE = "Usage: PYTHONPATH=src python -m recsys.demo.show_cosine <csv_path> <post_id> <user_post_id>"

if len(sys.argv) < 4:
    print(USAGE); sys.exit(1)

csv_path, pid, user_pid = sys.argv[1], sys.argv[2], sys.argv[3]
df = pd.read_csv(csv_path)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
df = df.dropna(subset=["timestamp"])

likes_col  = "likes_count"  if "likes_count"  in df.columns else None
shares_col = "shares_count" if "shares_count" in df.columns else None
likes_p95  = float(df[likes_col].quantile(0.95))  if likes_col  else 2000.0
shares_p95 = float(df[shares_col].quantile(0.95)) if shares_col else 2000.0
age_p95    = float(((df["timestamp"].max() - df["timestamp"]).dt.total_seconds()/3600.0).quantile(0.95)) or 72.0
max_ts     = df["timestamp"].max()

def make_vec(row):
    age_hours = (max_ts - pd.to_datetime(row["timestamp"], utc=True)).total_seconds()/3600.0
    raw = {
        "dwell_s": 0.0,
        "likes": float(row.get(likes_col, 0) or 0.0),
        "shares": float(row.get(shares_col, 0) or 0.0),
        "age_hours": age_hours,
        "session_depth": 1.0,
    }
    z = normalize(raw, max_likes=likes_p95 or 1.0, max_shares=shares_p95 or 1.0, max_age_hours=age_p95)
    F = fuzzify(z)
    inter = infer_interest(F)
    return post_vector(F, inter)

r1 = df[df["post_id"] == pid]
r2 = df[df["post_id"] == user_pid]
if r1.empty or r2.empty: raise SystemExit("One or both post_ids not found.")

v1 = make_vec(r1.iloc[0])
v2 = make_vec(r2.iloc[0])

sim = cosine(v2, v1)  
print(f"[scale] likes_p95={likes_p95:.1f} shares_p95={shares_p95:.1f} age_p95={age_p95:.1f}")
print(f"Cosine(user_post={user_pid}, post={pid}) = {sim:.3f}")
