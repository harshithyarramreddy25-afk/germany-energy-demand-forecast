"""Train/evaluate hourly German grid-load forecast vs seasonal-naive baseline.

Time-based split: last 14 days are the test set. Baseline = same hour last
week (lag_168h). Metrics are computed on real SMARD data at run time.
"""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .features import build, FEATURES
from .smard import fetch_load

def evaluate(df_raw, test_days=14):
    d = build(df_raw)
    cut = len(d) - test_days * 24
    tr, te = d.iloc[:cut], d.iloc[cut:]
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42)
    model.fit(tr[FEATURES], tr["load_mw"])
    pred = model.predict(te[FEATURES])
    base = te["lag_168h"].to_numpy()
    y = te["load_mw"].to_numpy()
    def mape(a, b): return float(np.mean(np.abs((a - b) / a)) * 100)
    metrics = {
        "data": "Real hourly German total grid load, Bundesnetzagentur | SMARD.de (filter 410), CC BY 4.0",
        "rows_total": int(len(d)),
        "period_start": str(d.timestamp.min()), "period_end": str(d.timestamp.max()),
        "test_hours": int(len(te)),
        "model_mae_mw": round(float(mean_absolute_error(y, pred)), 1),
        "model_rmse_mw": round(float(np.sqrt(mean_squared_error(y, pred))), 1),
        "model_mape_pct": round(mape(y, pred), 3),
        "baseline_seasonal_naive_mae_mw": round(float(mean_absolute_error(y, base)), 1),
        "baseline_seasonal_naive_mape_pct": round(mape(y, base), 3),
        "mean_load_mw_test": round(float(y.mean()), 1),
    }
    return model, metrics

if __name__ == "__main__":
    df = fetch_load(weeks=26)
    df.to_csv("data_snapshot.csv", index=False)
    _, m = evaluate(df)
    print(json.dumps(m, indent=2, default=str))
    open("metrics.json", "w").write(json.dumps(m, indent=2, default=str))
