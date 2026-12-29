"""Calendar + lag features for hourly load forecasting (no future leakage)."""
import numpy as np
import pandas as pd

FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "month_sin", "month_cos",
            "is_holiday", "is_christmas_period", "lag_24h", "lag_48h", "lag_168h", "roll_mean_24h", "roll_mean_168h"]

def _calendar(ts):
    """Calendar features for a Series/Index of timestamps."""
    ts = pd.Series(pd.to_datetime(ts))
    fixed = {(1,1),(5,1),(10,3),(12,25),(12,26)}
    return {
        "hour_sin": np.sin(2*np.pi*ts.dt.hour/24), "hour_cos": np.cos(2*np.pi*ts.dt.hour/24),
        "dow_sin": np.sin(2*np.pi*ts.dt.dayofweek/7), "dow_cos": np.cos(2*np.pi*ts.dt.dayofweek/7),
        "is_weekend": (ts.dt.dayofweek>=5).astype(int),
        "is_holiday": pd.Series([int((m,d) in fixed) for m,d in zip(ts.dt.month,ts.dt.day)], index=ts.index),
        "is_christmas_period": (((ts.dt.month==12)&(ts.dt.day>=24))|((ts.dt.month==1)&(ts.dt.day==1))).astype(int),
        "month_sin": np.sin(2*np.pi*ts.dt.month/12), "month_cos": np.cos(2*np.pi*ts.dt.month/12),
    }

def build(df):
    d = df.copy().sort_values("timestamp").reset_index(drop=True)
    ts = d["timestamp"]
    for k, v in _calendar(ts).items():
        d[k] = v.values
    d["lag_24h"] = d["load_mw"].shift(24)
    d["lag_48h"] = d["load_mw"].shift(48)
    d["lag_168h"] = d["load_mw"].shift(168)
    d["roll_mean_24h"] = d["load_mw"].shift(1).rolling(24).mean()
    d["roll_mean_168h"] = d["load_mw"].shift(1).rolling(168).mean()
    return d.dropna().reset_index(drop=True)


def next_hour_row(df):
    """Feature row for the hour AFTER the last observation.

    Calendar features use that future timestamp; lags/rolling means use only
    observed load (lag_24h = load 24h before the forecast hour, etc.).
    Previously the endpoint fed the last observed hour's own features to the
    model, so it predicted that hour, not the next one.
    """
    d = df.copy().sort_values("timestamp").reset_index(drop=True)
    if len(d) < 168:
        raise ValueError("need at least 168 hourly observations")
    series = pd.Series(d["load_mw"].to_numpy(), index=pd.to_datetime(d["timestamp"]))
    last_ts = series.index[-1]
    target = last_ts + pd.Timedelta(hours=1)
    def at(ts):
        if ts not in series.index:
            raise ValueError(f"missing hourly observation at {ts}")
        return float(series.loc[ts])
    row = {k: float(v.iloc[0]) for k, v in _calendar([target]).items()}
    row.update({
        "timestamp": target,
        "lag_24h": at(target - pd.Timedelta(hours=24)),
        "lag_48h": at(target - pd.Timedelta(hours=48)),
        "lag_168h": at(target - pd.Timedelta(hours=168)),
        "roll_mean_24h": float(series.iloc[-24:].mean()),
        "roll_mean_168h": float(series.iloc[-168:].mean()),
    })
    return pd.DataFrame([row])
