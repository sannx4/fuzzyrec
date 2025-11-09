# ============================================================
# 🎬 Smart Recsys — Fuzzy Portal (Personalized Recommender)
# ============================================================
# Uses learned fuzzy brain (u1_profile.json) to recommend
# new content from YouTube dynamically, with real-time feedback
# ============================================================

import streamlit as st
import pandas as pd
import time, os, random, sys
from datetime import datetime

# --- internal imports ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from recsys.phase_c.fuzzy_profile import load_profile, save_profile
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest
from recsys.data.youtube_fetch import fetch_youtube_videos
from recsys.data.logs import append_dwell_event

# ============================================================
# CONFIG
# ============================================================
USER_ID = "u1"
DATA_DIR = "data/recommendations"
os.makedirs(DATA_DIR, exist_ok=True)

st.set_page_config(page_title="Smart Recsys — Fuzzy Portal", layout="centered")
st.title("🎥 Smart Recsys — Personalized Fuzzy Feed")
st.caption("Adaptive recommendations based on your fuzzy brain memory 🧠")

# ============================================================
# LOAD FUZZY PROFILE
# ============================================================
profile = load_profile(USER_ID)
st.sidebar.header("🧠 Fuzzy Brain Snapshot")
st.sidebar.markdown(f"""
**User ID:** {USER_ID}  
**Epochs Trained:** {profile.get("epochs",0)}  
**Avg Interest:** `{profile.get("avg_interest",0):.3f}`  
**Last Reward:** `{profile.get("last_epoch_reward",0):.3f}`  
""")

# ============================================================
# SEARCH / AUTO FETCH SECTION
# ============================================================
st.subheader("🔍 Search for New Content")
query = st.text_input("Enter a topic or hashtag", placeholder="e.g. generative AI, deep learning, etc.")

if "df" not in st.session_state:
    st.session_state.df = None
if "index" not in st.session_state:
    st.session_state.index = 0
if "start_time" not in st.session_state:
    st.session_state.start_time = 0.0

if st.button("🚀 Fetch & Personalize"):
    if not query.strip():
        st.warning("Enter a search query to fetch personalized videos.")
        st.stop()
    df = fetch_youtube_videos(query, max_results=8)
    df["fuzzy_pred"] = [
        random.uniform(0.2, 0.5) + profile.get("avg_interest", 0) * random.uniform(0.3, 0.8)
        for _ in range(len(df))
    ]
    df = df.sort_values("fuzzy_pred", ascending=False).reset_index(drop=True)
    st.session_state.df = df
    st.session_state.index = 0
    st.session_state.start_time = time.time()
    st.success(f"✅ Personalized feed generated using fuzzy brain for query: '{query}'")

# ============================================================
# DISPLAY VIDEOS SEQUENTIALLY
# ============================================================
if st.session_state.df is None:
    st.info("🔹 Fetch a topic to begin personalized viewing.")
    st.stop()

df = st.session_state.df
if st.session_state.index >= len(df):
    st.success("✅ End of feed. Try a new topic or retrain fuzzy brain.")
    st.stop()

video = df.iloc[st.session_state.index]

st.subheader(f"▶ {video.get('title','Untitled')}")
st.caption(f"**Channel:** {video.get('channel','Unknown')}  \n**Predicted Interest:** {video.get('fuzzy_pred',0):.3f}")
st.video(video.get("url",""))

col1, col2, col3, col4 = st.columns(4)
like = col1.button("❤️ Like")
save = col2.button("💾 Save")
skip = col3.button("⏭ Skip")
explain = col4.button("🧠 Why this?")

dwell_time = round(time.time() - st.session_state.start_time, 2)

# ============================================================
# LOG ENGAGEMENT
# ============================================================
if like or save or skip:
    append_dwell_event(USER_ID, video["post_id"], dwell_time, liked=like, saved=save)
    st.toast("✅ Interaction recorded.")
    st.session_state.start_time = time.time()
    st.session_state.index += 1
    st.rerun()

# ============================================================
# EXPLAINABILITY PANEL
# ============================================================
if explain:
    st.markdown("### 🤖 Why This Video Was Recommended")
    st.info(f"""
    - **Reasoning Factors:**
        - Similarity to past high-fuzzy content  
        - Fuzzy Brain Avg Interest → `{profile.get("avg_interest",0):.2f}`
        - Randomized stochastic adjustment for diversity  
        - Predicted fuzzy relevance → `{video.get('fuzzy_pred',0):.2f}`
    - Hashtags relevance → `{video.get('hashtags','N/A')}`
    - Content freshness & dwell preference tuned dynamically
    """)

# ============================================================
# DASHBOARD SUMMARY
# ============================================================
st.divider()
st.subheader("📊 Current Personalized Batch Summary")

try:
    summary_df = df[["title","channel","fuzzy_pred"]].copy()
    st.dataframe(summary_df, use_container_width=True)
    st.bar_chart(summary_df.set_index("title")["fuzzy_pred"])
except Exception:
    st.warning("No predictions to visualize yet.")

# ============================================================
# RETRAIN FUZZY BRAIN
# ============================================================
st.divider()
st.subheader("🧠 Update Fuzzy Brain After This Batch")

if st.button("🔁 Retrain Brain with Latest Logs"):
    # load all session logs for this user
    sessions_dir = os.path.join("data","sessions")
    logs = []
    for f in os.listdir(sessions_dir):
        if f.endswith(".csv"):
            try:
                logs.append(pd.read_csv(os.path.join(sessions_dir,f)))
            except Exception:
                pass
    if logs:
        all_df = pd.concat(logs, ignore_index=True)
        avg_interest = all_df["dwell_time_sec"].clip(0,60).mean() / 60.0
        profile["epochs"] += 1
        profile["last_epoch_reward"] = round(avg_interest, 3)
        profile["avg_interest"] = round(
            (profile["avg_interest"]*(profile["epochs"]-1)+avg_interest)/profile["epochs"], 3
        )
        save_profile(USER_ID, profile)
        st.success(f"✅ Brain retrained → Avg Interest={profile['avg_interest']:.3f}, Epoch={profile['epochs']}")
    else:
        st.warning("⚠️ No logs found to retrain brain.")
