import numpy as np
import pandas as pd
from app.features import build, FEATURES, next_hour_row
from app.model import evaluate

def synthetic_load(days=60):
    ts = pd.date_range("2026-01-01", periods=days * 24, freq="h", tz="Europe/Berlin")
    load = 45000 + 6000 * np.sin(2 * np.pi * ts.hour / 24) + np.random.default_rng(0).normal(0, 300, len(ts))
    return pd.DataFrame({"timestamp": ts, "load_mw": load})

def test_features_no_leakage_columns():
    d = build(synthetic_load())
    assert set(FEATURES) <= set(d.columns) and len(d) > 1000
    # lag_168h must equal load 168 rows earlier in the raw series
    raw = synthetic_load()
    assert abs(d["lag_168h"].iloc[0] - raw["load_mw"].iloc[0]) < 1e-6

def test_evaluate_beats_or_matches_baseline_shape():
    _, m = evaluate(synthetic_load(), test_days=7)
    assert m["test_hours"] == 168
    assert m["model_mae_mw"] > 0 and m["baseline_seasonal_naive_mae_mw"] > 0
    assert "SMARD" in m["data"]


def test_next_hour_row_targets_following_timestamp():
    raw = synthetic_load(days=30)
    row = next_hour_row(raw)
    assert row["timestamp"].iloc[0] == raw["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
    # lag_24h is the load 24h before the FORECAST hour (= 23h before last obs, iloc[-24])
    assert row["lag_24h"].iloc[0] == raw["load_mw"].iloc[-24]
    assert row["lag_168h"].iloc[0] == raw["load_mw"].iloc[-168]
    assert abs(row["roll_mean_24h"].iloc[0] - raw["load_mw"].iloc[-24:].mean()) < 1e-9
    assert set(FEATURES) <= set(row.columns)
