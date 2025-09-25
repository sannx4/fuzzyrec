import pandas as pd
from recsys.data.clean import clean_events
from recsys.data.split_strict import split_per_user_time_aware

def test_strict_split_leakage():
    df = pd.read_csv("data/raw/Social Media Engagement Dataset.csv", parse_dates=["timestamp"])
    dfc = clean_events(df)
    train, val, test = split_per_user_time_aware(dfc)

    # time ordering holds per user
    for uid, g in dfc.groupby("user_id"):
        if len(g) > 5:  # skip very small users
            assert train[train.user_id==uid]["timestamp"].max() <= val[val.user_id==uid]["timestamp"].min()
