from collections import defaultdict
import math
from recsys.phase_b.fuzzy_core import (
    normalize, fuzzify, infer_interest, post_vector, cosine, build_user_vec
)

def precision_at_k(relevant, ranked_ids, k=10):
    hit = sum(1 for x in ranked_ids[:k] if x in relevant)
    return hit / max(1, k)

def recall_at_k(relevant, ranked_ids, k=10):
    if not relevant:
        return 0.0
    hit = sum(1 for x in ranked_ids[:k] if x in relevant)
    return hit / len(relevant)

def dcg_at_k(gains, k=10):
    return sum(g / math.log2(i+2) for i, g in enumerate(gains[:k]))

def ndcg_at_k(relevant, ranked_ids, k=10):
    gains = [1.0 if rid in relevant else 0.0 for rid in ranked_ids]
    dcg = dcg_at_k(gains, k)
    ideal = dcg_at_k(sorted(gains, reverse=True), k)
    return dcg / ideal if ideal > 0 else 0.0

def map_at_k(relevant, ranked_ids, k=10):
    if not relevant:
        return 0.0
    num_hits, acc = 0, 0.0
    for i, rid in enumerate(ranked_ids[:k], 1):
        if rid in relevant:
            num_hits += 1
            acc += num_hits / i
    return acc / len(relevant)

def intra_list_diversity(vectors):
    if len(vectors) < 2:
        return 0.0
    def cos(a,b):
        dot = sum(x*y for x,y in zip(a,b))
        na = math.sqrt(sum(x*x for x in a)) or 1.0
        nb = math.sqrt(sum(x*x for x in b)) or 1.0
        return dot/(na*nb)
    pairs = 0
    total = 0.0
    for i in range(len(vectors)):
        for j in range(i+1, len(vectors)):
            total += (1.0 - cos(vectors[i], vectors[j]))
            pairs += 1
    return total / pairs if pairs else 0.0

def score(user_vec, post_vec, interest):
    return 0.6*interest + 0.4*cosine(user_vec, post_vec)


USERS = ["u1","u2","u3"]
TRAIN_INTERACTIONS = {
    "u1": [
        {"id":"a","dwell_s":35,"likes":2,"shares":0,"age_hours":12,"session_depth":4,"engaged":True},
        {"id":"b","dwell_s":14,"likes":0,"shares":0,"age_hours":40,"session_depth":2,"engaged":False},
        {"id":"c","dwell_s":52,"likes":8,"shares":1,"age_hours":6,"session_depth":6},  
    ],
    "u2": [
        {"id":"d","dwell_s":48,"likes":5,"shares":0,"age_hours":5,"session_depth":5,"engaged":True},
        {"id":"e","dwell_s":20,"likes":1,"shares":0,"age_hours":20,"session_depth":3},
    ],
    "u3": [
        {"id":"f","dwell_s":10,"likes":0,"shares":0,"age_hours":50,"session_depth":2,"engaged":False},
        {"id":"g","dwell_s":60,"likes":10,"shares":2,"age_hours":2,"session_depth":7,"engaged":True},
    ],
}

TEST_POOL = {
    "u1": [
        {"id":"p1","dwell_s":40,"likes":12,"shares":1,"age_hours":2,"session_depth":6},
        {"id":"p2","dwell_s":10,"likes":3,"shares":0,"age_hours":30,"session_depth":3},
        {"id":"p3","dwell_s":58,"likes":20,"shares":3,"age_hours":1,"session_depth":8},
        {"id":"p4","dwell_s":25,"likes":0,"shares":0,"age_hours":4,"session_depth":5},
    ],
    "u2": [
        {"id":"p5","dwell_s":50,"likes":5,"shares":0,"age_hours":3,"session_depth":6},
        {"id":"p6","dwell_s":18,"likes":0,"shares":0,"age_hours":36,"session_depth":2},
        {"id":"p7","dwell_s":62,"likes":15,"shares":1,"age_hours":1,"session_depth":9},
    ],
    "u3": [
        {"id":"p8","dwell_s":12,"likes":0,"shares":0,"age_hours":30,"session_depth":2},
        {"id":"p9","dwell_s":55,"likes":8,"shares":1,"age_hours":2,"session_depth":7},
        {"id":"p10","dwell_s":42,"likes":2,"shares":0,"age_hours":5,"session_depth":5},
    ],
}

TEST_RELEVANT = {
    "u1": {"p1","p3"},
    "u2": {"p5","p7"},
    "u3": {"p9"},
}

def main(topk=3):
    user_vecs = {}
    for u in USERS:
        history = TRAIN_INTERACTIONS[u]
        user_vecs[u] = build_user_vec(history, alpha=0.85, dwell_thresh=0.5)

    precs, recs, ndcgs, maps, cover_set, divs = [], [], [], [], set(), []
    for u in USERS:
        user_vec = user_vecs[u]
        cands = TEST_POOL[u]
        scored = []
        vecs_for_div = []

        for p in cands:
            z = normalize(p)
            F = fuzzify(z)
            interest = infer_interest(F)
            pv = post_vector(F, interest)
            s = score(user_vec, pv, interest)
            scored.append((p["id"], s, pv))
        scored.sort(key=lambda x: x[1], reverse=True)

        top_ids = [pid for pid,_,_ in scored[:topk]]
        cover_set.update(top_ids)
        vecs_for_div = [pv for _,_,pv in scored[:topk]]

        rel = TEST_RELEVANT.get(u, set())
        precs.append(precision_at_k(rel, top_ids, topk))
        recs.append(recall_at_k(rel, top_ids, topk))
        ndcgs.append(ndcg_at_k(rel, top_ids, topk))
        maps.append(map_at_k(rel, top_ids, topk))
        divs.append(intra_list_diversity(vecs_for_div))

    # 3) aggregate + print
    def avg(xs): return sum(xs)/len(xs) if xs else 0.0
    print("Users:", USERS)
    print(f"Top@{topk}  Precision={avg(precs):.3f}  Recall={avg(recs):.3f}  MAP={avg(maps):.3f}  NDCG={avg(ndcgs):.3f}")
    print(f"Coverage={len(cover_set)} items,  Diversity={avg(divs):.3f}")

if __name__ == "__main__":
    main()
