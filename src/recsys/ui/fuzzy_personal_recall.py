# ============================================================
# 🧠 Smart Recsys — Fuzzy Personal Recall Recommender
# ============================================================
# Recommends only content related to what the user has already watched.
# Uses fuzzy engagement weights from past sessions to find & rank similar topics.

from __future__ import annotations
import os, sys, time, math
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

# --- Import fuzzy engine and helper modules ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest
from recsys.data.youtube_fetch import fetch_youtube_videos
from recsys.data.logs import create_new_session, append_event
from recsys.phase_c.fuzzy_profile import load_profile, save_profile

# ============================================================
# CONFIG
# ============================================================
USER_ID = "u1"
SESS_DIR = Path("data/sessions")
REC_DIR = Path("data/recommendations")
for d in [SESS_DIR, REC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FUZZY_WEIGHT = 0.8
TOPIC_WEIGHT = 0.2
TOP_K_TOPICS = 5
CANDS_PER_TOPIC = 5

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def read_all_sessions() -> pd.DataFrame:
    """Combine all previous user session CSVs."""
    files = list(SESS_DIR.glob("session_*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)

def extract_keywords(text: str) -> list[str]:
    import re
    return [t.lower() for t in re.findall(r"[a-zA-Z0-9#@]+", str(text)) if len(t) > 2]

def build_topic_map(history: pd.DataFrame) -> dict[str, float]:
    """Derive topics and their fuzzy-weighted importance."""
    if history.empty:
        return {}

    topic_weights = {}
    for _, row in history.iterrows():
        base = 1.0
        if row.get("liked", 0) == 1: base += 0.5
        if row.get("saved", 0) == 1: base += 0.3
        dwell = float(row.get("dwell_time_sec", 0))
        base += min(dwell / 20.0, 1.0)
        fuzzy_val = min(base / 3.0, 1.0)

        for w in extract_keywords(row.get("title", "")):
            topic_weights[w] = topic_weights.get(w, 0) + fuzzy_val

    # Sort and return top topics
    return dict(sorted(topic_weights.items(), key=lambda x: x[1], reverse=True)[:TOP_K_TOPICS])

def similarity(a: set[str], b: set[str]) -> float:
    if not a or not b: return 0.0
    inter = len(a & b)
    return inter / math.sqrt(len(a) * len(b))

def rank_candidates(cands: pd.DataFrame, topics: dict[str, float]) -> pd.DataFrame:
    """Combine fuzzy interest + topic similarity."""
    if cands.empty: return cands
    scores, reasons = [], []
    seed_terms = set(topics.keys())
    for _, row in cands.iterrows():
        toks = set(extract_keywords(row.get("title", "")) + extract_keywords(row.get("description", "")))
        sim = similarity(toks, seed_terms)
        raw = {"dwell_s": 0, "likes": 0, "shares": 0, "age_hours": 6, "session_depth": 2}
        z = normalize(raw)
        F = fuzzify(z)
        fuzzy_val = infer_interest(F)
        score = FUZZY_WEIGHT * fuzzy_val + TOPIC_WEIGHT * sim
        scores.append(round(score, 3))
        reasons.append(f"Fuzzy={fuzzy_val:.2f}, TopicSim={sim:.2f} → {score:.2f}")
    out = cands.copy()
    out["fuzzy_score"] = scores
    out["reason"] = reasons
    return out.sort_values("fuzzy_score", ascending=False)

# ============================================================
# STREAMLIT UI
# ============================================================
st.set_page_config(page_title="Smart Recsys — Personal Recall", layout="centered")
st.title("🧠 Smart Recsys — Personal Recall Feed")
st.caption("Recommendations based entirely on your previous watch history.")

if "session_path" not in st.session_state:
    st.session_state.session_path = None
    st.session_state.df_ranked = None
    st.session_state.idx = 0
    st.session_state.start_time = 0.0

# Start new session
if st.session_state.session_path is None:
    if st.button("🚀 Start Personalized Feed"):
        path = create_new_session()
        st.session_state.session_path = path
        st.session_state.start_time = time.time()
        st.toast(f"Session created → {path}")
    else:
        st.info("Click **Start Personalized Feed** to begin.")
        st.stop()

# ============================================================
# Generate personal recommendations
# ============================================================
if st.session_state.df_ranked is None:
    history = read_all_sessions()
    if history.empty:
        st.error("No prior sessions found. Please use the main viewer first.")
        st.stop()

    topics = build_topic_map(history)
    if not topics:
        st.error("No topics could be extracted from your history.")
        st.stop()

    st.success(f"🎯 Detected interest topics: {', '.join(list(topics.keys()))}")

    frames = []
    for topic in topics.keys():
        try:
            df = fetch_youtube_videos(topic, max_results=CANDS_PER_TOPIC)
            frames.append(df)
        except Exception as e:
            st.warning(f"⚠️ Could not fetch for topic '{topic}': {e}")

    if not frames:
        st.error("No candidate videos found.")
        st.stop()

    cands = pd.concat(frames, ignore_index=True).drop_duplicates("post_id")
    ranked = rank_candidates(cands, topics)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_path = REC_DIR / f"recs_{USER_ID}_personal_{ts}.csv"
    ranked.to_csv(out_path, index=False)
    st.session_state.df_ranked = ranked.reset_index(drop=True)
    st.success(f"🧩 Generated {len(ranked)} personalized recommendations")

# ============================================================
# Video Display Section
# ============================================================
dfR = st.session_state.df_ranked
if st.session_state.idx >= len(dfR):
    st.success("✅ End of personalized videos.")
    st.stop()

row = dfR.iloc[st.session_state.idx]
st.subheader(f"▶ {row.get('title','Untitled')}")
st.caption(f"Channel: {row.get('channel','Unknown')}")
st.video(row.get("url", ""))

col1, col2, col3, col4 = st.columns(4)
like = col1.button("❤️ Like")
save = col2.button("💾 Save")
next_vid = col3.button("▶ Next")
explain = col4.button("🧠 Why this?")

# Log dwell time
dwell_time = round(time.time() - st.session_state.start_time, 2)

if like:
    append_event(st.session_state.session_path, "recall", row["post_id"], row["title"], liked=1)
    st.toast("❤️ Liked!")
if save:
    append_event(st.session_state.session_path, "recall", row["post_id"], row["title"], saved=1)
    st.toast("💾 Saved!")
if next_vid:
    append_event(st.session_state.session_path, "recall", row["post_id"], row["title"], dwell_time_sec=dwell_time)
    st.session_state.idx += 1
    st.session_state.start_time = time.time()
    st.rerun()

if explain:
    st.markdown("### 🧠 Why this video?")
    st.info(f"""
    - Based on your history topics: `{', '.join(list(build_topic_map(read_all_sessions()).keys()))}`
    - Reason: {row.get('reason','No details')}
    - Formula: **{FUZZY_WEIGHT:.0%} Fuzzy Interest + {TOPIC_WEIGHT:.0%} Topic Similarity**
    """)

st.divider()
st.subheader("📊 Recent Interactions")
try:
    logs = pd.read_csv(st.session_state.session_path)
    st.dataframe(logs.tail(8), use_container_width=True)
except Exception as e:
    st.warning(str(e))
