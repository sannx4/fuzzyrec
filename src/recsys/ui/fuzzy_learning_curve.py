# ============================================================
# 📈 Smart Recsys — Fuzzy Learning Evolution Viewer
# ============================================================

import streamlit as st
import pandas as pd
import os
import plotly.graph_objects as go

st.set_page_config(page_title="Fuzzy Learning Evolution", layout="wide")
st.title("📈 Fuzzy Learning Evolution")

# ============================================================
# 🗂️ Directory Setup
# ============================================================
EPOCH_DIR = "data/fuzzy_epochs"
os.makedirs(EPOCH_DIR, exist_ok=True)

# ============================================================
# 🎯 Select User ID (default: u1)
# ============================================================
user_id = st.text_input("Enter User ID", value="u1")

epoch_file = os.path.join(EPOCH_DIR, f"{user_id}_epochs.csv")

if not os.path.exists(epoch_file):
    st.warning(f"No epoch log found for user **{user_id}** yet. Run training first.")
    st.stop()

# ============================================================
# 📊 Load and Display Epoch Data
# ============================================================
try:
    df = pd.read_csv(epoch_file)
    if df.empty:
        st.warning("Epoch log file exists but is empty.")
        st.stop()
except Exception as e:
    st.error(f"Error loading epoch log: {e}")
    st.stop()

st.success(f"✅ Loaded {len(df)} epochs for user `{user_id}`")

# ============================================================
# 🔍 Summary Metrics
# ============================================================
col1, col2, col3, col4 = st.columns(4)
col1.metric("📅 Epochs", len(df))
col2.metric("🔥 Latest Avg Interest", f"{df['avg_interest'].iloc[-1]:.3f}")
col3.metric("⚡ Last Reward", f"{df['last_reward'].iloc[-1]:+.3f}")
col4.metric("🧭 Stability", f"{df['stability'].iloc[-1]:.3f}")

st.divider()

# ============================================================
# 📈 Plot Learning Curves
# ============================================================

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df["epoch"],
    y=df["avg_interest"],
    mode="lines+markers",
    name="Average Interest",
    line=dict(color="#2EC4B6", width=3)
))

fig.add_trace(go.Scatter(
    x=df["epoch"],
    y=df["last_reward"],
    mode="lines+markers",
    name="Reward (Δ)",
    line=dict(color="#FF9F1C", width=2, dash="dot")
))

fig.add_trace(go.Scatter(
    x=df["epoch"],
    y=df["stability"],
    mode="lines+markers",
    name="Stability",
    line=dict(color="#E71D36", width=2, dash="dash")
))

fig.update_layout(
    title="📊 Fuzzy Profile Learning Evolution Over Epochs",
    xaxis_title="Epoch",
    yaxis_title="Score Value",
    template="plotly_dark",
    legend=dict(orientation="h", y=-0.2, x=0.3),
    height=600,
)

st.plotly_chart(fig, use_container_width=True)

# ============================================================
# 🧠 Detailed Epoch Table
# ============================================================
st.subheader("📋 Epoch Log Details")
st.dataframe(df.sort_values("epoch", ascending=False), use_container_width=True)

# ============================================================
# 🧩 Notes
# ============================================================
st.info("""
- **Avg Interest** → how much engagement improves cumulatively per session.  
- **Reward (Δ)** → the immediate change since last epoch.  
- **Stability** → how consistent the engagement pattern is over time.  
Each new session automatically updates this file (`data/fuzzy_epochs/u1_epochs.csv`).
""")
