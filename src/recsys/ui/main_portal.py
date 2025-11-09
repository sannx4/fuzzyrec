import streamlit as st
import os, sys, pandas as pd

# Ensure imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from recsys.data.youtube_fetch import fetch_youtube_videos
from recsys.data.logs import create_new_session, append_event
from recsys.phase_c.fuzzy_recommender import build_user_vector, recommend_videos
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest

# -----------------------------------------------------
# Streamlit setup
# -----------------------------------------------------
st.set_page_config(page_title="Smart Recsys Portal", layout="wide")
st.sidebar.title("🧠 Smart Recsys Navigation")
page = st.sidebar.radio("Select Mode", ["🎥 Watch & Log", "📊 Fuzzy Analytics", "🎯 Fuzzy Recommender"])

SESSION_DIR = "data/sessions"
os.makedirs(SESSION_DIR, exist_ok=True)

# -----------------------------------------------------
# PAGE 1: WATCH & LOG
# -----------------------------------------------------
if page == "🎥 Watch & Log":
    st.title("🎥 Smart Recsys — Search & Log Reels")
    st.caption("Search → Watch → Log → Analyze")

    for key, default in {
        "session_path": None,
        "query": "",
        "df": None,
        "idx": 0,
        "start_time": 0.0,
    }.items():
        st.session_state.setdefault(key, default)

    if st.session_state.session_path is None:
        st.info("Start a new viewing session to begin logging engagement.")
        if st.button("🚀 Start Session"):
            path = create_new_session()
            st.session_state.session_path = path
            st.success(f"Session created → `{path}`")
        st.stop()

    query = st.text_input("🔍 Search topic or hashtag", value=st.session_state.query)

    if st.button("Search"):
        if query.strip():
            try:
                df = fetch_youtube_videos(query, max_results=10)
                st.session_state.query = query
                st.session_state.df = df
                st.session_state.idx = 0
                st.session_state.start_time = 0.0
                st.toast(f"✅ Fetched {len(df)} videos for '{query}'")
            except Exception as e:
                st.error(f"Error fetching YouTube results: {e}")
                st.stop()

    if st.session_state.df is None:
        st.warning("Enter a query and press Search to start viewing videos.")
        st.stop()

    df = st.session_state.df
    if st.session_state.idx >= len(df):
        st.success("✅ You've watched all videos! Try a new query.")
        st.stop()

    video = df.iloc[st.session_state.idx]
    st.subheader(video.get("title", "Untitled"))
    st.caption(f"**Channel:** {video.get('channel', 'Unknown')}")
    st.video(video.get("url", ""))

    col1, col2, col3, col4 = st.columns(4)
    like = col1.button("❤️ Like")
    save = col2.button("💾 Save")
    next_vid = col3.button("▶ Next")
    analyze = col4.button("🧠 Why this?")

    import time
    dwell_time = round(time.time() - st.session_state.start_time, 2)

    if like:
        append_event(st.session_state.session_path, st.session_state.query, video["post_id"], video["title"], liked=1)
        st.toast("❤️ Like logged!")

    if save:
        append_event(st.session_state.session_path, st.session_state.query, video["post_id"], video["title"], saved=1)
        st.toast("💾 Save logged!")

    if next_vid:
        append_event(
            st.session_state.session_path,
            st.session_state.query,
            video["post_id"],
            video["title"],
            dwell_time_sec=dwell_time,
        )
        st.session_state.start_time = time.time()
        st.session_state.idx = (st.session_state.idx + 1) % len(df)
        st.rerun()

    st.divider()
    st.subheader("📊 Live Log")
    logs = pd.read_csv(st.session_state.session_path)
    st.dataframe(logs.tail(5), use_container_width=True)

# -----------------------------------------------------
# PAGE 2: FUZZY ANALYTICS
# -----------------------------------------------------
elif page == "📊 Fuzzy Analytics":
    st.title("📊 Fuzzy Engagement Analytics")
    from recsys.ui.analytics_fuzzy_dashboard import *  # reuse your dashboard script

# -----------------------------------------------------
# PAGE 3: FUZZY RECOMMENDER
# -----------------------------------------------------
elif page == "🎯 Fuzzy Recommender":
    st.title("🎯 Personalized Fuzzy Recommendations")

    sessions = [f for f in os.listdir(SESSION_DIR) if f.endswith(".csv")]
    if not sessions:
        st.warning("No session logs available.")
        st.stop()

    session_file = st.selectbox("Choose a Session", sessions)
    session_path = os.path.join(SESSION_DIR, session_file)
    df = pd.read_csv(session_path)

    # Build user profile
    st.info("Building fuzzy-based user profile...")
    user_vec = build_user_vector(df)

    # Load available catalog
    catalog_path = os.path.join("data", "content_meta.csv")
    if not os.path.exists(catalog_path):
        st.error("❌ No content catalog found. Please run the Watch tab first.")
        st.stop()

    catalog_df = pd.read_csv(catalog_path)

    # Generate recommendations
    st.info("Generating top personalized fuzzy recommendations...")
    recs = recommend_videos(user_vec, catalog_df, top_n=7)

    st.dataframe(recs, use_container_width=True)

    # Optional: Visualize recommendation strength
    import plotly.express as px
    fig = px.bar(recs, x="title", y="rank_score", color="similarity",
                 title="🔥 Recommended Content (Fuzzy Similarity × Interest)",
                 color_continuous_scale="Viridis")
    st.plotly_chart(fig, use_container_width=True)
