import pandas as pd
from recsys.data.clean import clean_events
from recsys.data.sessionize import sessionize

def test_sessionization():
    df = pd.read_csv("data/raw/Social Media Engagement Dataset.csv", parse_dates=["timestamp"])
    dfc = clean_events(df)
    dfs = sessionize(dfc)
    assert "session_id" in dfs.columns
    assert "session_depth" in dfs.columns
    # sanity: session_depth always starts at 1
    assert dfs.groupby(["user_id","session_id"])["session_depth"].min().eq(1).all()
