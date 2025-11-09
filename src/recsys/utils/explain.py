# src/recsys/utils/explain.py
from datetime import datetime

def generate_explanation(user_row, rec_row, fuzzy_score: float, sim_score: float) -> str:
    """
    Generate a natural language explanation for why a video was recommended.
    """
    dwell_time = round(user_row.get("dwell_time_sec", 0), 1)
    hashtags = rec_row.get("hashtags", "")
    title = rec_row.get("title", "this video")

    time_of_day = datetime.now().strftime("%A %I:%M %p")
    reasons = []

    # dwell-time based
    if dwell_time > 10:
        reasons.append(f"you watched similar content for {dwell_time}s earlier")
    elif dwell_time > 5:
        reasons.append("you recently explored similar topics")
    else:
        reasons.append("you interacted with related posts")

    # similarity-based
    if sim_score > 0.6:
        reasons.append(f"this post shares trending themes like {hashtags.split()[0] if hashtags else '#topics'}")
    elif sim_score > 0.3:
        reasons.append("it has moderate similarity to your past interests")

    # fuzzy engagement
    if fuzzy_score > 0.6:
        reasons.append("you showed strong engagement recently")
    elif fuzzy_score > 0.3:
        reasons.append("you showed moderate engagement recently")

    reason_text = "Because " + ", and ".join(reasons) + f". It fits your viewing pattern ({time_of_day})."
    return reason_text.capitalize()
