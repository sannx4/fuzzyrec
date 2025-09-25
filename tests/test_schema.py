import pandas as pd
from recsys.data.clean import clean_events
from recsys.data.schema import validate_events_schema

def test_schema_validation():
    df = pd.read_csv("data/raw/Social Media Engagement Dataset.csv")
    dfc = clean_events(df)
    report = validate_events_schema(dfc)
    assert report["ok"], f"Schema errors: {report['errors']}"
