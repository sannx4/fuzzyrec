import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
from recsys.phase_b.fuzzy_core import normalize, fuzzify, infer_interest

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    interests, true_eng = [], []

    for _, row in df.iterrows():
        z = normalize({
            "dwell_s": row.get("dwell_s", 0),
            "likes": row["likes_count"],
            "shares": row["shares_count"],
            "age_hours": row.get("age_hours", 9999),
            "session_depth": row.get("session_depth", 0),
        })
        F = fuzzify(z)
        interests.append(infer_interest(F))
        # define "true engagement" as engagement rate or shares/impressions
        te = row.get("engagement_rate", 0.0)
        true_eng.append(te)

    df2 = pd.DataFrame({"interest": interests, "true_eng": true_eng})
    df2["bin"] = pd.qcut(df2["interest"], args.bins, labels=False, duplicates="drop")
    grouped = df2.groupby("bin").mean()

    print(grouped)

    plt.plot(grouped["interest"], grouped["true_eng"], marker="o")
    plt.xlabel("Fuzzy Interest (bin avg)")
    plt.ylabel("True Engagement (avg)")
    plt.title("Calibration of Fuzzy Interest vs True Engagement")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()
