# ============================================================
# 🎥 Smart Recsys — Search-based Reels Demo
# ============================================================

import sys, os, time
import streamlit as st
import pandas as pd

# --- 🔧 Ensure correct import path for 'recsys' package ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))  # -> /Users/san/recsys
src_path = os.path.join(project_root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# --- Import after sys.path fix ---
from recsys.data.youtube_fetch import fetch_youtube_videos
from recsys.data.logs import create_new_session, append_event

# ============================================================
# Streamlit App Configuration
# ============================================================
st.set_page_config(page_title="Smart Recsys Reels", layout="centered")
st.title("🎥 Smart Recsys — Search-based Reels Demo")
st.caption("Search → Watch → Log → Analyze Engagement")

# ============================================================
# State Initialization
# ============================================================
for key, default in {
    "session_path": None,
    "query": "",
    "df": None,
    "idx": 0,
    "start_time": 0.0,
}.items():
    st.session_state.setdefault(key, default)

# ============================================================
# Create a New Session
# ============================================================
if st.session_state.session_path is None:
    st.info("👋 Start a new viewing session to begin logging engagement.")
    if st.button("🚀 Start Session"):
        path = create_new_session()
        st.session_state.session_path = path
        st.success(f"✅ Session created → `{path}`")
    st.stop()

# ============================================================
# Search Bar
# ============================================================
query = st.text_input("🔍 Search topic or hashtag", value=st.session_state.query)

if st.button("Search"):
    if query.strip():
        try:
            df = fetch_youtube_videos(query, max_results=10)
            st.session_state.query = query
            st.session_state.df = df
            st.session_state.idx = 0
            st.session_state.start_time = time.time()
            st.toast(f"✅ Fetched {len(df)} videos for '{query}'")
        except Exception as e:
            st.error(f"⚠️ Error fetching YouTube results: {e}")
            st.stop()

# No search yet
if st.session_state.df is None:
    st.warning("Enter a query and press Search to start viewing videos.")
    st.stop()

# ============================================================
# Display Current Video
# ============================================================
df = st.session_state.df

if st.session_state.idx >= len(df):
    st.success("✅ You've watched all videos! Try a new query or start over.")
    st.stop()

video = df.iloc[st.session_state.idx]
title = video.get("title", "Untitled")
channel = video.get("channel", "Unknown")
url = video.get("url", "")

st.subheader(f"▶ {title}")
st.caption(f"**Channel:** {channel}")
st.video(url)

# ============================================================
# Interaction Buttons
# ============================================================
col1, col2, col3, col4 = st.columns(4)
like = col1.button("❤️ Like")
save = col2.button("💾 Save")
next_vid = col3.button("▶ Next")
analyze = col4.button("🧠 Why this?")

# ============================================================
# Engagement Logging
# ============================================================
dwell_time = round(time.time() - st.session_state.start_time, 2)
post_id = video.get("post_id", video.get("url", "unknown"))

if like:
    append_event(st.session_state.session_path, st.session_state.query, post_id, title, liked=1)
    st.toast("❤️ Like logged!")

if save:
    append_event(st.session_state.session_path, st.session_state.query, post_id, title, saved=1)
    st.toast("💾 Save logged!")

if next_vid:
    append_event(
        st.session_state.session_path,
        st.session_state.query,
        post_id,
        title,
        dwell_time_sec=dwell_time,
    )
    st.session_state.start_time = time.time()
    st.session_state.idx = (st.session_state.idx + 1) % len(df)  # safe cyclic navigation
    st.rerun()

# ============================================================
# Explainability Section
# ============================================================
if analyze:
    st.markdown("### 🤖 Recommendation Explanation")
    st.info(f"""
    - **Query:** `{st.session_state.query}`
    - **Dwell time:** `{dwell_time:.2f}s`
    - **Engagement weights:** Likes / Saves / Watch duration  
    - **Hashtags:** `{video.get('hashtags', 'N/A')}`
    - **Channel influence:** `{channel}`
    - **Freshness & popularity** also affect ranking.
    """)

# ============================================================
# Live Log Viewer
# ============================================================
st.divider()
st.subheader("📊 Live Session Log (latest)")

try:
    logs = pd.read_csv(st.session_state.session_path)
    if not logs.empty:
        st.dataframe(logs.tail(10), use_container_width=True)
    else:
        st.info("No interactions logged yet.")
except Exception as e:
    st.warning(f"⚠️ {e}")

# ============================================================
# Footer
# ============================================================
st.divider()
st.caption("🚀 Developed as part of the Smart Recsys Fuzzy Engagement System")
