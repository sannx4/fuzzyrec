from __future__ import annotations
import numpy as np
import pandas as pd

def fuzzify_dwell_time(seconds: float) -> dict:
    """
    Convert dwell time (in seconds) into fuzzy membership degrees.
    Returns dict: {'Low', 'Medium', 'High'}
    """
    x = seconds
    low = max(0, min(1, (5 - x) / 5))           # fully low if ≤0, fades to 0 at 5s
    medium = max(0, 1 - abs(x - 8) / 5)         # centered at 8s
    high = max(0, min(1, (x - 8) / 7))          # rises after 8s
    return {"Low": round(low, 2), "Medium": round(medium, 2), "High": round(high, 2)}

def fuzzify_recency(hours_ago: float) -> dict:
    """
    Simple fuzzy mapping for freshness/recency.
    """
    x = hours_ago
    fresh = max(0, min(1, (12 - x) / 12))       # newer = fresher
    old = 1 - fresh
    return {"Fresh": round(fresh, 2), "Old": round(old, 2)}

def infer_interest(*,dwell_time: float, hours_ago: float) -> tuple[float, str]:
    """
    Apply fuzzy rules to infer overall interest level.
    Returns (interest_score, explanation)
    """
    dwell = fuzzify_dwell_time(dwell_time)
    recent = fuzzify_recency(hours_ago)

    # Fuzzy rule base
    # 1. Long dwell + fresh → very interested
    # 2. Medium dwell + fresh → moderately interested
    # 3. Low dwell + old → not interested
    score = (
        0.8 * dwell["High"] * recent["Fresh"]
        + 0.5 * dwell["Medium"] * recent["Fresh"]
        + 0.3 * dwell["Medium"] * recent["Old"]
        + 0.1 * dwell["Low"] * recent["Old"]
    )

    explanation = (
        f"Dwell={dwell}, Recency={recent} → Interest≈{round(score, 2)} "
        f"({'High' if score>0.6 else 'Medium' if score>0.3 else 'Low'})"
    )
    return round(score, 2), explanation

def tri(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    return (x - a) / (b - a) if x < b else (c - x) / (c - b)

def trap(x, a, b, c, d):
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if a < x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)

def normalize(raw, max_likes: float = 2000.0, max_shares: float = 2000.0, max_age_hours: float = 72.0):
    """
    Normalize raw signals into [0,1] for fuzzification.
    - max_likes / max_shares: scaling caps (can set from dataset percentiles)
    - max_age_hours: cap for recency (72h default = 3 days window)
    """
    return {
        "dwell": min(raw.get("dwell_s", 0) / 60.0, 1.0),  
        "likes": min(raw.get("likes", 0) / max_likes, 1.0),
        "shares": min(raw.get("shares", 0) / max_shares, 1.0),
        "recency": 1.0 - min(raw.get("age_hours", 9999) / max_age_hours, 1.0),
        "session_depth": min(raw.get("session_depth", 0) / 10.0, 1.0),
    }

def fuzzify(z):
    low  = lambda x: trap(x, 0.0, 0.0, 0.25, 0.45)
    med  = lambda x: tri(x, 0.25, 0.55, 0.75)
    high = lambda x: trap(x, 0.55, 0.75, 1.0, 1.0)

    rec_low  = lambda x: trap(x, 0.0, 0.0, 0.25, 0.45)
    rec_med  = lambda x: tri(x, 0.35, 0.55, 0.75)
    rec_high = lambda x: trap(x, 0.70, 0.85, 1.0, 1.0)

    sh_med  = lambda x: tri(x, 0.15, 0.35, 0.60)
    sh_high = lambda x: trap(x, 0.35, 0.60, 1.0, 1.0)

    return {
        "dwell": {"low": low(z["dwell"]), "med": med(z["dwell"]), "high": high(z["dwell"])},
        "likes": {"low": low(z["likes"]), "med": med(z["likes"]), "high": high(z["likes"])},
        "shares": {"low": low(z["shares"]), "med": sh_med(z["shares"]), "high": sh_high(z["shares"])},
        "recency": {"low": rec_low(z["recency"]), "med": rec_med(z["recency"]), "high": rec_high(z["recency"])},
        "session_depth": {
            "low": low(z["session_depth"]), "med": med(z["session_depth"]), "high": high(z["session_depth"])
        },
    }

def _interest_mfs(y):
    weak = trap(y, 0.0, 0.0, 0.25, 0.45)
    moderate  = tri(y, 0.30, 0.50, 0.70)
    strong = trap(y, 0.55, 0.75, 1.0, 1.0)
    return {"weak": weak, "moderate": moderate, "strong": strong}

def infer_interest(F):
    r1  = min(F["dwell"]["high"], F["recency"]["high"])       
    r2  = min(F["dwell"]["high"], F["shares"]["high"])        
    r3  = min(F["dwell"]["high"], F["likes"]["high"])         
    r4  = min(F["shares"]["high"], F["recency"]["high"])      
    r5  = min(F["session_depth"]["high"], F["dwell"]["high"]) 

    r6  = min(F["dwell"]["med"], F["recency"]["high"])        
    r7  = min(F["likes"]["med"], F["recency"]["high"])        
    r8  = min(F["shares"]["med"], F["dwell"]["med"])          
    r12 = min(F["recency"]["low"], F["shares"]["high"])       

    r9  = min(F["dwell"]["low"], F["recency"]["low"])         
    r10 = min(F["likes"]["low"], F["shares"]["low"])          
    r11 = min(F["session_depth"]["low"], F["dwell"]["low"])   

    r13 = F["shares"]["high"]  
    strong_clip   = max(r1, r2, r3, r4, r5, r13)
    moderate_clip = max(r6, r7, r8, r12)
    weak_clip     = max(r9, r10, r11)

    
    ys = [i/100 for i in range(101)]
    num = den = 0.0
    for y in ys:
        M = _interest_mfs(y)
        out = max(min(M["weak"], weak_clip),
                  min(M["moderate"], moderate_clip),
                  min(M["strong"], strong_clip))
        num += y * out
        den += out

    if den > 0:
        return num / den

    
    fallback = 0.5*F["shares"]["high"] + 0.3*F["likes"]["high"] + 0.2*F["recency"]["med"]
    return fallback


def post_vector(F, interest):
    return [
        F["dwell"]["high"], F["recency"]["high"],
        F["shares"]["high"], F["likes"]["high"],
        F["session_depth"]["high"], interest
    ]

def cosine(a, b):
    import math
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)

def update_user_vec(user_vec, post_vec, engaged: bool, alpha: float = 0.85, weight: float = 1.0):
    if not engaged:
        return user_vec
    beta = 1.0 - alpha
    return [alpha*u + beta*weight*p for u, p in zip(user_vec, post_vec)]

def build_user_vec(history, alpha: float = 0.85, dwell_thresh: float = 0.5,
                   max_likes: float = 2000.0, max_shares: float = 2000.0):
    """
    Build a user vector from past interactions.
    history: iterable of dicts with raw signals and an optional boolean 'engaged' flag.
    """
    u = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    for rec in history:
        z = normalize(rec, max_likes=max_likes, max_shares=max_shares)
        F = fuzzify(z)
        interest = infer_interest(F)
        pv = post_vector(F, interest)

        engaged = rec.get("engaged", (interest >= dwell_thresh) or
                          (rec.get("likes", 0) > 0) or (rec.get("shares", 0) > 0))

        w = 1.5 if rec.get("shares", 0) > 0 else 1.0
        u = update_user_vec(u, pv, engaged=engaged, alpha=alpha, weight=w)
    return u
