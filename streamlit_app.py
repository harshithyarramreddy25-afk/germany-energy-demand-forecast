"""Streamlit dashboard: real SMARD load, forecast vs actual on test window."""
import streamlit as st
from app.features import build, FEATURES
from app.model import evaluate
from app.smard import fetch_load

st.title("Germany Electricity Demand Forecast")
st.caption("Real data: Bundesnetzagentur | SMARD.de (total grid load, filter 410), CC BY 4.0")
df = fetch_load(weeks=26)
model, metrics = evaluate(df)
d = build(df)
te = d.iloc[-14 * 24:].copy()
te["forecast_mw"] = model.predict(te[FEATURES])
st.line_chart(te.set_index("timestamp")[["load_mw", "forecast_mw"]])
st.json(metrics)
