from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, post_vector
from recsys.phase_b.scoring import score

# toy user profile (start neutral)
user_vec = [0,0,0,0,0,0]

posts = [
    {"id": "p1", "dwell_s": 40, "likes": 12, "shares": 1, "age_hours": 2,  "session_depth": 6},
    {"id": "p2", "dwell_s": 10, "likes": 3,  "shares": 0, "age_hours": 30, "session_depth": 3},
    {"id": "p3", "dwell_s": 58, "likes": 20, "shares": 3, "age_hours": 1,  "session_depth": 8},
]

scored = []
for p in posts:
    z = normalize(p)
    F = fuzzify(z)
    interest = infer_interest(F)
    pv = post_vector(F, interest)
    s = score(user_vec, pv, interest)
    scored.append((p["id"], round(interest,3), round(s,3)))

print(sorted(scored, key=lambda x: x[2], reverse=True))
