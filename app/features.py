"""Calendar + lag features for hourly load forecasting (no future leakage)."""
import numpy as np
import pandas as pd

FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "month_sin", "month_cos",
            "is_holiday", "is_christmas_period", "lag_24h", "lag_48h", "lag_168h", "roll_mean_24h", "roll_mean_168h"]

def build(df):
    d = df.copy().sort_values("timestamp").reset_index(drop=True)
    ts = d["timestamp"]
    d["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24)
    d["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7)
    d["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7)
    d["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    # German nationwide public holidays (fixed dates) + Christmas/New Year period,
    # when industrial load drops sharply. Movable feasts (Easter etc.) are a
    # documented limitation / next step.
    fixed = {(1,1),(5,1),(10,3),(12,25),(12,26)}
    d["is_holiday"] = [int((m, dd) in fixed) for m, dd in zip(ts.dt.month, ts.dt.day)]
    d["is_christmas_period"] = ((ts.dt.month == 12) & (ts.dt.day >= 24) |
                                (ts.dt.month == 1) & (ts.dt.day == 1)).astype(int)
    d["month_sin"] = np.sin(2 * np.pi * ts.dt.month / 12)
    d["month_cos"] = np.cos(2 * np.pi * ts.dt.month / 12)
    d["lag_24h"] = d["load_mw"].shift(24)
    d["lag_48h"] = d["load_mw"].shift(48)
    d["lag_168h"] = d["load_mw"].shift(168)
    d["roll_mean_24h"] = d["load_mw"].shift(1).rolling(24).mean()
    d["roll_mean_168h"] = d["load_mw"].shift(1).rolling(168).mean()
    return d.dropna().reset_index(drop=True)
