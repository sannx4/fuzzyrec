from recsys.phase_b.fuzzy_core import (
    normalize, fuzzify, infer_interest, post_vector, cosine,
    build_user_vec
)

def score(user_vec, post_vec, interest):
    return 0.6*interest + 0.4*cosine(user_vec, post_vec)

def main():
    history = [
        {"dwell_s": 38, "likes": 5,  "shares": 0, "age_hours": 6,  "session_depth": 5, "engaged": True},
        {"dwell_s": 12, "likes": 0,  "shares": 0, "age_hours": 30, "session_depth": 2, "engaged": False},
        {"dwell_s": 55, "likes": 12, "shares": 1, "age_hours": 3,  "session_depth": 7, "engaged": True},
        {"dwell_s": 22, "likes": 1,  "shares": 0, "age_hours": 15, "session_depth": 3},  
    ]
    user_vec = build_user_vec(history, alpha=0.85, dwell_thresh=0.5)

    candidates = [
        {"id": "p1", "dwell_s": 40, "likes": 12, "shares": 1, "age_hours": 2,  "session_depth": 6},
        {"id": "p2", "dwell_s": 10, "likes": 3,  "shares": 0, "age_hours": 30, "session_depth": 3},
        {"id": "p3", "dwell_s": 58, "likes": 20, "shares": 3, "age_hours": 1,  "session_depth": 8},
        {"id": "p4", "dwell_s": 25, "likes": 0,  "shares": 0, "age_hours": 4,  "session_depth": 5},
    ]

    scored = []
    for p in candidates:
        z = normalize(p)
        F = fuzzify(z)
        interest = infer_interest(F)
        pv = post_vector(F, interest)
        s = score(user_vec, pv, interest)
        scored.append((p["id"], round(interest,3), round(s,3)))

    ranked = sorted(scored, key=lambda x: x[2], reverse=True)
    print("UserVec:", [round(v,3) for v in user_vec])
    print("id | interest | score")
    for r in ranked:
        print(f"{r[0]:<3} {r[1]:>8} {r[2]:>8}")

if __name__ == "__main__":
    main()

