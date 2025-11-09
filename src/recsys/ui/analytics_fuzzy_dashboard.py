# ============================================================
# 🧠 Smart Recsys — Fuzzy Engagement Analytics Dashboard (v2)
# ============================================================

import streamlit as st
import pandas as pd
import os, sys
import plotly.express as px
import json
import plotly.express as px

# --- Path setup ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest
from recsys.phase_c.fuzzy_profile import load_profile, save_profile

# --- Streamlit setup ---
st.set_page_config(page_title="Smart Recsys — Fuzzy Analytics", layout="wide")
st.title("🧠 Smart Recsys — Fuzzy Engagement Analytics")
st.caption("Analyze engagement across sessions using fuzzy logic and cognitive memory.")

# ============================================================
# Load session files
# ============================================================
SESSION_DIR = os.path.join("data", "sessions")
os.makedirs(SESSION_DIR, exist_ok=True)

sessions = sorted(
    [f for f in os.listdir(SESSION_DIR) if f.startswith("session_") and f.endswith(".csv")]
)

if not sessions:
    st.error("❌ No session logs found. Run the main Streamlit app and record interactions first.")
    st.stop()

# ============================================================
# Choose session or combine all
# ============================================================
colA, colB = st.columns([3, 1])
selected_file = colA.selectbox("📂 Choose a session", ["📊 Combine All Sessions"] + sessions)
combine_all = selected_file == "📊 Combine All Sessions"

if combine_all:
    df_list = []
    for f in sessions:
        try:
            df_tmp = pd.read_csv(os.path.join(SESSION_DIR, f))
            df_tmp["session_file"] = f
            df_list.append(df_tmp)
        except Exception as e:
            st.warning(f"⚠️ Could not read {f}: {e}")
    df = pd.concat(df_list, ignore_index=True)
    st.success(f"🧠 Merged {len(sessions)} sessions → {len(df)} total interactions")
else:
    df = pd.read_csv(os.path.join(SESSION_DIR, selected_file))
    st.info(f"📄 Analyzing single session: **{selected_file}**")

st.divider()

# ============================================================
# Validate core columns
# ============================================================
possible_ids = ["post_id", "video_id", "title", "url"]
id_col = next((col for col in possible_ids if col in df.columns), None)
if id_col is None:
    st.error("❌ Missing identifier column. Expected: post_id, video_id, title, or url.")
    st.write("Available columns:", list(df.columns))
    st.stop()

# ============================================================
# Compute fuzzy_score if needed
# ============================================================
if "fuzzy_score" not in df.columns:
    st.warning("⚙️ Recomputing fuzzy engagement scores (no fuzzy_score column found)...")

    def compute_fuzzy(row):
        raw = {
            "dwell_s": row.get("dwell_time_sec", 0),
            "likes": row.get("liked", 0),
            "shares": row.get("saved", 0),
            "age_hours": 6,
            "session_depth": 3,
        }
        z = normalize(raw)
        F = fuzzify(z)
        return infer_interest(F)

    df["fuzzy_score"] = df.apply(compute_fuzzy, axis=1)

# ============================================================
# 🎯 High-Level Metrics
# ============================================================
st.header("📈 Session Metrics Overview")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("🎬 Videos Watched", df[id_col].nunique())
col2.metric("❤️ Likes", int(df.get("liked", pd.Series()).sum()))
col3.metric("💾 Saves", int(df.get("saved", pd.Series()).sum()))
col4.metric("⚡ Avg Fuzzy Engagement", f"{df['fuzzy_score'].mean():.3f}")
col5.metric("🔥 Max Fuzzy Score", f"{df['fuzzy_score'].max():.3f}")

st.divider()

# ============================================================
# 🧠 Adaptive Brain Update (Cumulative Learning)
# ============================================================
st.subheader("🧩 Adaptive Fuzzy Brain")
USER_ID = "u1"

if st.button("🧠 Train/Update Fuzzy Brain"):
    profile = load_profile(USER_ID)

    new_mean = df["fuzzy_score"].mean()
    profile["epochs"] += 1
    profile["last_epoch_reward"] = round(new_mean, 4)
    profile["avg_interest"] = round(
        (profile["avg_interest"] * (profile["epochs"] - 1) + new_mean) / profile["epochs"], 4
    )

    # append last 20 samples for short-term memory
    hist = df[["title", "fuzzy_score"]].tail(20).to_dict("records")
    profile["history"].extend(hist)
    profile["history"] = profile["history"][-50:]  # keep last 50 entries

    save_profile(USER_ID, profile)
    st.success(f"✅ Brain updated: Epoch {profile['epochs']} | Avg Interest → {profile['avg_interest']:.3f}")

# ============================================================
# 🧩 Narrative Insight Summary
# ============================================================
avg = df["fuzzy_score"].mean()
max_val = df["fuzzy_score"].max()
likes = int(df.get("liked", pd.Series()).sum())
saves = int(df.get("saved", pd.Series()).sum())

if avg < 0.2:
    level, tone = "Low", "⚪ Weak attention span — improve early visual retention."
elif avg < 0.4:
    level, tone = "Moderate", "🟡 Average attention — refine emotional cues & structure."
else:
    level, tone = "High", "🟢 Strong interest — emotional + cognitive engagement achieved."

st.subheader("🧠 Engagement Summary")
st.info(f"""
**Engagement Level:** {level}  
**Avg Fuzzy Score:** {avg:.3f} **Max Score:** {max_val:.3f}  
❤️ Likes: {likes} 💾 Saves: {saves}  
{tone}
""")

# ============================================================
# 📊 Query-Level Fuzzy Insights
# ============================================================
st.subheader("🔍 Fuzzy Engagement by Query")

if "query" not in df.columns:
    st.warning("No queries found; showing global fuzzy score distribution.")
    st.bar_chart(df["fuzzy_score"])
else:
    agg_df = (
        df.groupby("query")
        .agg({"fuzzy_score": "mean", "liked": "sum", "saved": "sum"})
        .reset_index()
        .sort_values("fuzzy_score", ascending=False)
    )

    st.dataframe(agg_df, use_container_width=True)
    fig = px.bar(
        agg_df,
        x="query",
        y="fuzzy_score",
        color="fuzzy_score",
        color_continuous_scale="Tealgrn",
        title="🔥 Engagement Intensity by Query",
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 🎥 Video-Level Breakdown
# ============================================================
st.subheader("🎥 Video Engagement Breakdown")

def interpret(score):
    if score < 0.2: return "😐 Low"
    elif score < 0.4: return "🙂 Medium"
    elif score < 0.6: return "🔥 High"
    else: return "🚀 Viral"

df["engagement_label"] = df["fuzzy_score"].apply(interpret)

video_agg = (
    df.groupby(id_col)
    .agg({
        "title": "first",
        "fuzzy_score": "mean",
        "liked": "sum",
        "saved": "sum",
        "dwell_time_sec": "mean",
    })
    .reset_index()
    .sort_values("fuzzy_score", ascending=False)
)

video_agg["Engagement Level"] = video_agg["fuzzy_score"].apply(interpret)
st.dataframe(video_agg, use_container_width=True)

# ============================================================
# 🧭 Cross-Session Trends
# ============================================================
if combine_all:
    st.subheader("🧩 Engagement Trends Across Sessions")
    session_summary = (
        df.groupby("session_file")
        .agg({"fuzzy_score": "mean", "liked": "sum", "saved": "sum"})
        .reset_index()
    )
    fig3 = px.line(
        session_summary,
        x="session_file",
        y="fuzzy_score",
        markers=True,
        title="📅 Fuzzy Engagement Evolution Over Sessions",
    )
    st.plotly_chart(fig3, use_container_width=True)

# ============================================================
# 💡 Strategic Takeaways
# ============================================================
st.divider()
st.markdown("### 🧭 Strategic Takeaways")
st.markdown("""
- ❤️ **Likes** → emotional resonance  
- 💾 **Saves** → memory or future recall intent  
- ⏱ **Dwell Time** → strongest fuzzy weight in engagement learning  
- 🧩 **Multi-session merging** → cognitive consistency tracking  
- 🧠 Use profile updates to train your Fuzzy Brain for adaptive recommendations
""")

st.success("✅ Multi-Session Fuzzy Analytics Completed — Brain Ready for Next Epoch")

PROFILE_DIR = "data/fuzzy_profiles"
PROFILE_PATH = os.path.join(PROFILE_DIR, "u1_profile.json")

st.divider()
st.subheader("📈 Fuzzy Brain Learning Evolution")

if os.path.exists(PROFILE_PATH):
    try:
        with open(PROFILE_PATH) as f:
            profile = json.load(f)
        history = pd.DataFrame(profile.get("history", []))

        if not history.empty:
            # compute improvement trend
            history["delta_interest"] = history["avg_interest"].diff().fillna(0)
            avg_trend = history["delta_interest"].mean()

            st.markdown(f"**Epochs Trained:** {len(history)} | "
                        f"Current Avg Interest:** {profile.get('avg_interest', 0):.3f} | "
                        f"Average Improvement per Epoch:** {avg_trend:.3f}")

            fig = px.line(
                history,
                x="epoch",
                y=["avg_interest", "reward"],
                markers=True,
                labels={"value": "Score", "variable": "Metric"},
                title="📊 Evolution of Fuzzy Brain Learning Over Epochs"
            )
            fig.update_layout(
                yaxis_range=[0, 1],
                legend_title_text="Metrics",
                template="plotly_white",
                legend=dict(x=0.8, y=1.1)
            )
            st.plotly_chart(fig, use_container_width=True)

            # optional bar chart of improvement rate
            fig_delta = px.bar(
                history,
                x="epoch",
                y="delta_interest",
                title="🔥 Interest Growth per Epoch",
                color_discrete_sequence=["#00CC96"]
            )
            st.plotly_chart(fig_delta, use_container_width=True)

        else:
            st.warning("No epoch history yet — run multiple sessions to train the fuzzy brain.")
    except Exception as e:
        st.error(f"Error loading fuzzy profile: {e}")
else:
    st.info("🧩 Fuzzy profile not found. It will be created automatically after you run a few viewing sessions.")
