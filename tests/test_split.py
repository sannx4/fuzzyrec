import pandas as pd
from recsys.data.split import split_events

def test_split_no_overlap_and_full_coverage():
    # Load raw and ensure timestamp is parsed
    df = pd.read_csv("data/raw/Social Media Engagement Dataset.csv", parse_dates=["timestamp"])

    # Run split
    train, val, test = split_events(df, seed=42)

    # No overlaps (by original row identity via index reset in split we compare lengths)
    assert len(train) + len(val) + len(test) == len(df)

    # Time ordering sanity: last row of train <= first row of val <= first row of test
    # (Only if timestamp exists; our dataset has it)
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()
