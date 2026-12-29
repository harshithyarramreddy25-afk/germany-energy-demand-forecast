"""FastAPI: next-hour load forecast from recent history supplied by caller."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from .features import build, FEATURES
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
    d = build(s["df"])
    last = d.iloc[[-1]]
    # features of the last observed hour approximate the next hour's lags;
    # documented simplification for the demo endpoint.
    pred = float(s["model"].predict(last[FEATURES])[0])
    return {"based_on_last_observation": str(last.timestamp.iloc[0]),
            "last_load_mw": float(last.load_mw.iloc[0]),
            "forecast_next_hour_mw": round(pred, 1)}
