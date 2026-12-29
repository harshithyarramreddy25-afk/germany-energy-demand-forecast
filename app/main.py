"""FastAPI: next-hour load forecast from recent history supplied by caller."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from .features import FEATURES, next_hour_row
from .model import evaluate
from .smard import fetch_load

app = FastAPI(title="Germany Energy Demand Forecast", version="1.0.0")
_state = {}

def _ensure():
    if "model" not in _state:
        df = fetch_load(weeks=26)
        model, metrics = evaluate(df)
        _state.update(model=model, metrics=metrics, df=df)
    return _state

@app.get("/health")
def health():
    return {"status": "ok", "source": "Bundesnetzagentur | SMARD.de filter 410"}

@app.get("/metrics")
def metrics():
    return _ensure()["metrics"]

@app.get("/forecast/next-hour")
def next_hour():
    s = _ensure()
    row = next_hour_row(s["df"])  # features built for last_observation + 1h
    pred = float(s["model"].predict(row[FEATURES])[0])
    df = s["df"].sort_values("timestamp")
    return {"based_on_last_observation": str(df.timestamp.iloc[-1]),
            "forecast_for": str(row.timestamp.iloc[0]),
            "last_load_mw": float(df.load_mw.iloc[-1]),
            "forecast_next_hour_mw": round(pred, 1)}
