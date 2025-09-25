# src/recsys/demo/validate_posts_csv.py
import argparse, math
import pandas as pd
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, post_vector

def precision_at_k(relevant, ranked_ids, k=10):
    return sum(1 for x in ranked_ids[:k] if x in relevant) / max(1, k)

def recall_at_k(relevant, ranked_ids, k=10):
    return 0.0 if not relevant else sum(1 for x in ranked_ids[:k] if x in relevant) / len(relevant)

def dcg_at_k(gains, k=10):
    return sum(g / math.log2(i+2) for i, g in enumerate(gains[:k]))

def ndcg_at_k(relevant, ranked_ids, k=10):
    gains = [1.0 if rid in relevant else 0.0 for rid in ranked_ids]
    dcg = dcg_at_k(gains, k); ideal = dcg_at_k(sorted(gains, reverse=True), k)
    return dcg/ideal if ideal>0 else 0.0

def map_at_k(relevant, ranked_ids, k=10):
    if not relevant: return 0.0
    num, acc = 0, 0.0
    for i, rid in enumerate(ranked_ids[:k], 1):
        if rid in relevant:
            num += 1; acc += num / i
    return acc / len(relevant)

def intra_list_diversity(vectors):
    if len(vectors) < 2: return 0.0
    def cos(a,b):
        import math
        dot = sum(x*y for x,y in zip(a,b))
        na = math.sqrt(sum(x*x for x in a)) or 1.0
        nb = math.sqrt(sum(x*x for x in b)) or 1.0
        return dot/(na*nb)
    total, pairs = 0.0, 0
    for i in range(len(vectors)):
        for j in range(i+1, len(vectors)):
            total += (1.0 - cos(vectors[i], vectors[j])); pairs += 1
    return total/pairs if pairs else 0.0

def final_score(interest, w_interest=1.0):
    return w_interest * interest

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--post-id-col", default="post_id")
    ap.add_argument("--timestamp-col", default="timestamp")
    ap.add_argument("--likes-col", default="likes_count")
    ap.add_argument("--shares-col", default="shares_count")
    ap.add_argument("--impr-col", default="impressions")     # not used directly, but handy if you add rates later
    ap.add_argument("--engrate-col", default="engagement_rate")
    ap.add_argument("--cohort-cols", nargs="+", default=["platform"])
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--relevance-quantile", type=float, default=0.75)
    ap.add_argument("--max-likes", type=float, default=None)
    ap.add_argument("--max-shares", type=float, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for col in [args.post_id_col, args.timestamp_col]:
        if col not in df.columns:
            raise SystemExit(f"Missing required column: {col}")

    df[args.timestamp_col] = pd.to_datetime(df[args.timestamp_col], utc=True, errors="coerce")
    df = df.dropna(subset=[args.timestamp_col])
    if df.empty:
        raise SystemExit("No valid timestamps after parsing.")

    if args.likes_col in df.columns and df[args.likes_col].notna().any():
        likes_p95 = float(df[args.likes_col].quantile(0.95))
    else:
        likes_p95 = 2000.0
    if args.shares_col in df.columns and df[args.shares_col].notna().any():
        shares_p95 = float(df[args.shares_col].quantile(0.95))
    else:
        shares_p95 = 2000.0

    max_likes  = args.max_likes  if args.max_likes  is not None else (likes_p95 or 1.0)
    max_shares = args.max_shares if args.max_shares is not None else (shares_p95 or 1.0)

    print(f"[scale] using max_likes={max_likes:.1f} (p95), max_shares={max_shares:.1f} (p95)")

    groups = df.groupby(args.cohort_cols, dropna=False)
    topk = args.topk

    precs, recs, maps, ndcgs, divs, cover = [], [], [], [], [], set()
    cohort_count = 0

    for cohort_values, g in groups:
        g = g.copy()
        if len(g) < topk + 1:
            continue

        max_ts = g[args.timestamp_col].max()
        g["age_hours"] = (max_ts - g[args.timestamp_col]).dt.total_seconds() / 3600.0

        scores, vecs, ids = [], [], []
        for _, r in g.iterrows():
            raw = {
                "dwell_s": 0.0,  
                "likes": float(r.get(args.likes_col, 0) or 0.0),
                "shares": float(r.get(args.shares_col, 0) or 0.0),
                "age_hours": float(r["age_hours"]),
                "session_depth": 1.0,
            }
            z = normalize(raw, max_likes=max_likes, max_shares=max_shares)
            F = fuzzify(z)
            interest = infer_interest(F)
            sc = final_score(interest)
            scores.append(sc)
            vecs.append([F["dwell"]["high"], F["recency"]["high"], F["shares"]["high"],
                         F["likes"]["high"], F["session_depth"]["high"], interest])
            ids.append(str(r[args.post_id_col]))

        g = g.assign(_score=scores, _id=ids)

        if args.engrate_col not in g.columns:
            raise SystemExit(f"Missing engagement column: {args.engrate_col}")
        q = g[args.engrate_col].quantile(args.relevance_quantile)
        relevant = set(g.loc[g[args.engrate_col] >= q, "_id"].astype(str))

        g_sorted = g.sort_values("_score", ascending=False)
        top_ids = g_sorted["_id"].head(topk).tolist()
        cover.update(top_ids)

        precs.append(precision_at_k(relevant, top_ids, topk))
        recs.append(recall_at_k(relevant, top_ids, topk))
        ndcgs.append(ndcg_at_k(relevant, top_ids, topk))
        maps.append(map_at_k(relevant, top_ids, topk))

        top_vecs = [vecs[g_sorted.index.get_loc(idx)] for idx in g_sorted.index[:topk]]
        divs.append(intra_list_diversity(top_vecs))

        cohort_count += 1

    def avg(xs): return sum(xs)/len(xs) if xs else 0.0
    print(f"Cohorts evaluated: {cohort_count}")
    print(f"Top@{topk}  Precision={avg(precs):.3f}  Recall={avg(recs):.3f}  MAP={avg(maps):.3f}  NDCG={avg(ndcgs):.3f}")
    print(f"Coverage={len(cover)} items,  Diversity={avg(divs):.3f}")

if __name__ == "__main__":
    main()
