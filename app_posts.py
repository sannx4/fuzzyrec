import os, sys, json
from io import BytesIO
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest, post_vector

try:
    from recsys.phase_b.fuzzy_core import explain_rules
    HAS_RULES = True
except Exception:
    HAS_RULES = False

st.set_page_config(page_title="Fuzzy Recommender · Explainable Demo", layout="wide")
st.title("Smart Recommender Scores")

st.caption("Pick a post → we’ll show how the system reads the signals, applies fuzzy rules, and produces an interest score.")

st.markdown("### 1) Choose your data")
csv_path = st.text_input("CSV file (your posts)", value="data/raw/Social Media Engagement Dataset.csv")
art_path = st.text_input("Model file (from `recsys.cli fit`)", value="artifacts/fuzzy_model.json")

c = st.columns(2)
with c[0]:
    post_id_col = st.text_input("Column: Post ID", value="post_id")
with c[1]:
    ts_col = st.text_input("Column: Time/Date", value="timestamp")

c2 = st.columns(2)
with c2[0]:
    likes_col  = st.text_input("Column: Likes", value="likes_count")
with c2[1]:
    shares_col = st.text_input("Column: Shares", value="shares_count")

st.divider()

@st.cache_data
def load_df(path, ts_col):
    df = pd.read_csv(path)
    if ts_col not in df.columns:
        raise RuntimeError(f"Missing timestamp column: {ts_col}")
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col])
    return df

if not os.path.exists(csv_path):
    st.warning("Please provide a valid CSV path."); st.stop()

try:
    df = load_df(csv_path, ts_col)
except Exception as e:
    st.error(f"CSV load error: {e}")
    st.stop()

LIK95 = SH95 = AGE95 = None
if os.path.exists(art_path):
    try:
        ART = json.load(open(art_path))
        LIK95 = float(ART["scaling"]["likes_p95"])
        SH95  = float(ART["scaling"]["shares_p95"])
        AGE95 = float(ART["scaling"]["age_p95"])
        st.success(f"Model loaded   likes_p95={LIK95:.0f}, shares_p95={SH95:.0f}, age_p95={AGE95:.0f}h")
    except Exception as e:
        st.error(f"Could not read artifact: {e}")

if any(v is None for v in (LIK95, SH95, AGE95)):
    st.info("No/invalid model → using automatic p95 from this CSV (demo mode).")
    LIK95 = float(df[likes_col].quantile(0.95))  if likes_col  in df.columns else 2000.0
    SH95  = float(df[shares_col].quantile(0.95)) if shares_col in df.columns else 2000.0
    max_ts = df[ts_col].max()
    AGE95 = float(((max_ts - df[ts_col]).dt.total_seconds()/3600.0).quantile(0.95) or 72.0)

st.caption(f"Scaling in use → likes_p95={LIK95:.0f}, shares_p95={SH95:.0f}, age_p95={AGE95:.0f}h")

st.markdown("### 2) Pick a post to explain")
post_ids = df[post_id_col].dropna().astype(str).unique().tolist()
if not post_ids:
    st.error("No post IDs found."); st.stop()

sel = st.selectbox("Choose a Post ID", options=post_ids, index=0)

row = df[df[post_id_col].astype(str) == str(sel)].iloc[0]
max_ts = df[ts_col].max()
age_hours = float((max_ts - pd.to_datetime(row[ts_col], utc=True)).total_seconds() / 3600.0)

raw = {
    "dwell_s": 0.0,   
    "likes": float(row.get(likes_col, 0) or 0.0),
    "shares": float(row.get(shares_col, 0) or 0.0),
    "age_hours": age_hours,
    "session_depth": 1.0,
}


z = normalize(raw, max_likes=LIK95 or 1.0, max_shares=SH95 or 1.0, max_age_hours=AGE95 or 72.0)
F = fuzzify(z)
interest = infer_interest(F)
pv = post_vector(F, interest)


st.markdown("### 3) What the system sees (layman view)")


st.json({
    "post_id": str(sel),
    "timestamp": str(row[ts_col]),
    "likes": int(raw["likes"]),
    "shares": int(raw["shares"]),
    "age_hours": round(age_hours, 2),
})


st.markdown("#### Overall Interest (0–1)")
st.progress(min(max(float(interest), 0.0), 1.0))
st.metric("Interest score", f"{interest:.3f}", help="Computed by fuzzy rules and defuzzified via centroid method")


st.markdown("####  Inputs normalized to 0–1 (so they’re comparable)")
fig, ax = plt.subplots(figsize=(6, 3))
names = list(z.keys())
vals  = [z[k] for k in names]
ax.bar(names, vals)
ax.set_ylim(0, 1)
ax.set_ylabel("normalized")
ax.set_xticklabels(names, rotation=15, ha="right")
st.pyplot(fig)


st.markdown("#### Shape of the post (high-membership + interest)")
labels = ["dwell","recency","shares","likes","session_depth","interest"]
highs  = [F["dwell"]["high"], F["recency"]["high"], F["shares"]["high"],
          F["likes"]["high"], F["session_depth"]["high"], float(interest)]
angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
highs  = np.r_[highs, highs[0]]
angles = np.r_[angles, angles[0]]
fig2 = plt.figure(figsize=(5, 5))
ax2 = fig2.add_subplot(111, polar=True)
ax2.plot(angles, highs)
ax2.fill(angles, highs, alpha=0.2)
ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(labels)
ax2.set_yticks([0.25, 0.5, 0.75])
ax2.set_ylim(0, 1)
st.pyplot(fig2)

buf = BytesIO(); fig2.savefig(buf, format="png", bbox_inches="tight", dpi=200)
st.download_button("⬇️ Download radar as PNG", data=buf.getvalue(),
                   file_name=f"fuzzy_radar_{sel}.png", mime="image/png")

st.divider()

st.markdown("### 4)  Why did it score like that?")
if HAS_RULES:
    rules = explain_rules(F)
    if rules:
        for desc, val in rules[:5]:
            st.write(f"• **{desc}** — strength **{val:.3f}**")
    else:
        st.write("_No rules fired (edge case)._")
else:
    st.info("Rule explanations are not enabled. (Add `explain_rules` to `fuzzy_core.py` to show them here.)")

st.caption("Tip: You can pre-generate scores with `recsys.cli score` to add cohort Top-K and distribution plots later.")
