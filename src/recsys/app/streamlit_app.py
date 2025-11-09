import streamlit as st
import pandas as pd
import time, os
from recsys.data.youtube_fetch import fetch_youtube_videos
from recsys.data.logs import create_new_session, append_event

st.set_page_config(page_title="Smart Recsys Reels", layout="centered")
st.title("🎥 Smart Recsys — Search-based Reels Demo")
st.caption("Type a topic or hashtag → watch → log → analyze engagement")

# ---------------------------
# INITIAL SESSION STATE
# ---------------------------
if "session_path" not in st.session_state:
    st.session_state.session_path = None
    st.session_state.query = ""
    st.session_state.df = None
    st.session_state.idx = 0
    st.session_state.start_time = 0.0

# ---------------------------
# START NEW SESSION
# ---------------------------
if st.session_state.session_path is None:
    st.info("👋 Start a new viewing session to begin logging engagement.")
    if st.button("🚀 Start Session"):
        path = create_new_session()
        st.session_state.session_path = path
        st.success(f"Session created → `{path}`")
    st.stop()

# ---------------------------
# SEARCH BAR
# ---------------------------
query = st.text_input("🔍 Search topic or hashtag", value=st.session_state.query)
if st.button("Search"):
    if query.strip():
        df = fetch_youtube_videos(query, max_results=8)
        st.session_state.query = query
        st.session_state.df = df
        st.session_state.idx = 0
        st.session_state.start_time = time.time()

# no search yet
if st.session_state.df is None:
    st.warning("Enter a query and press Search to start viewing.")
    st.stop()

# ---------------------------
# DISPLAY CURRENT VIDEO
# ---------------------------
df = st.session_state.df
if st.session_state.idx >= len(df):
    st.success("✅ End of results. Try another query or restart session.")
    st.stop()

video = df.iloc[st.session_state.idx]
st.subheader(video["title"])
st.caption(f"Channel: {video['channel']}")
st.video(video["url"])

# ---------------------------
# INTERACTION BUTTONS
# ---------------------------
col1, col2, col3, col4 = st.columns(4)
like = col1.button("❤️ Like")
save = col2.button("💾 Save")
next_vid = col3.button("▶ Next")
analyze = col4.button("🧠 Why this?")

# measure dwell time since last video load
dwell_time = round(time.time() - st.session_state.start_time, 2)

if like:
    append_event(st.session_state.session_path, st.session_state.query, video["post_id"], video["title"], liked=1)
    st.toast("❤️ Liked logged!")

if save:
    append_event(st.session_state.session_path, st.session_state.query, video["post_id"], video["title"], saved=1)
    st.toast("💾 Saved logged!")

if next_vid:
    append_event(st.session_state.session_path, st.session_state.query, video["post_id"], video["title"], dwell_time_sec=dwell_time)
    st.session_state.start_time = time.time()
    st.session_state.idx += 1
    st.rerun()

# ---------------------------
# EXPLANATION
# ---------------------------
if analyze:
    st.markdown("### 🤖 Recommendation Explanation")
    st.info(f"""
    - Query: `{st.session_state.query}`
    - Dwell time: `{dwell_time:.2f}` s
    - Likes/Saves → influence next ranking
    - Hashtag relevance → `{video.get('hashtags', 'N/A')}`
    - Channel popularity & freshness also factor in
    """)

# ---------------------------
# SHOW LIVE SESSION LOG
# ---------------------------
st.divider()
st.subheader("📊 Current Session Log (recent)")
try:
    logs = pd.read_csv(st.session_state.session_path)
    st.dataframe(logs.tail(5), use_container_width=True)
except Exception as e:
    st.warning(str(e))
