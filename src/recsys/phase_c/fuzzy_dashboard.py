# ============================================================
# 🎯 Smart Recsys — Fuzzy Recommendation Dashboard
# ============================================================

from __future__ import annotations
import os, sys, pandas as pd, json, streamlit as st
import matplotlib.pyplot as plt

# --- ensure imports work regardless of working directory ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from recsys.phase_c.fuzzy_profile import load_profile
from recsys.phase_c.fuzzy_selector import get_top_recommendations

# ============================================================
# STREAMLIT SETUP
# ============================================================
st.set_page_config(page_title="Fuzzy Brain Dashboard", layout="wide")
st.title("🧠 Smart Recsys — Fuzzy Brain Dashboard")
st.caption("Visualize how your fuzzy recommender learns and recommends new content.")

PROFILE_DIR = "data/fuzzy_profiles"
if not os.path.exists(PROFILE_DIR):
    st.error("No fuzzy profiles found. Please run training first using fuzzy_epoch_trainer.py.")
    st.stop()

# ============================================================
# USER SELECTION
# ============================================================
users = [f.replace("_profile.json", "") for f in os.listdir(PROFILE_DIR) if f.endswith(".json")]
selected_user = st.selectbox("👤 Select a user profile", users)

profile = load_profile(selected_user)
st.success(f"Loaded fuzzy profile for `{selected_user}`")

# ============================================================
# 🧠 BRAIN METRICS OVERVIEW
# ============================================================
st.subheader("📊 Fuzzy Brain Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Interest", f"{profile.get('avg_interest', 0.0):.3f}")
col2.metric("Dwell Bias", f"{profile.get('dwell_bias', 0.0):.3f}")
col3.metric("Like Bias", f"{profile.get('like_bias', 0.0):.3f}")
col4.metric("Save Bias", f"{profile.get('save_bias', 0.0):.3f}")

st.divider()

# ============================================================
# 🧩 RECOMMENDED CONTENT
# ============================================================
st.subheader("🎥 Top Recommended Videos (Fuzzy Ranked)")

top_df = get_top_recommendations(selected_user, top_n=10)
st.dataframe(top_df[["title", "fuzzy_score", "reason"]], use_container_width=True)

# ============================================================
# 📈 VISUALIZE FUZZY DISTRIBUTIONS
# ============================================================
st.subheader("📈 Fuzzy Interest Distribution")

fig, ax = plt.subplots()
ax.hist(top_df["fuzzy_score"], bins=10, color="skyblue", edgecolor="black")
ax.set_xlabel("Fuzzy Score")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Fuzzy Scores")
st.pyplot(fig)

# ============================================================
# 🧠 INDIVIDUAL REASON INSIGHTS
# ============================================================
st.subheader("🔍 Explanation of Recommendations")
for _, row in top_df.head(5).iterrows():
    st.markdown(
        f"""
        **🎬 {row['title']}**
        - Fuzzy Score: `{row['fuzzy_score']:.3f}`
        - 🧩 Reason: {row['reason']}
        - 💡 Interpretation: {'High Interest' if row['fuzzy_score']>0.6 else 'Moderate' if row['fuzzy_score']>0.3 else 'Low Interest'}
        """
    )

st.divider()
st.caption("⚙️ Generated dynamically using your fuzzy brain profile and content metadata.")
