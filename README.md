# Germany Energy Demand Forecast

Hourly forecast of Germany's total electricity grid load using **real public
data** from SMARD (Bundesnetzagentur), with a gradient-boosting model,
calendar/holiday/lag features, a seasonal-naive baseline, FastAPI serving, a
Streamlit dashboard, Docker, tests and CI.

Data: Bundesnetzagentur | SMARD.de, filter 410
(Stromverbrauch: Gesamt / Netzlast), CC BY 4.0. No API key needed.

## Why this project
Energy forecasting is central to Germany's Energiewende: grid operators,
utilities, Stadtwerke and energy-trading teams hire for exactly this —
time-series features, honest baselines, leakage-safe evaluation and serving.

## Method
- Fetch last 26 weeks of hourly load via the SMARD chart-data JSON API.
- Features: cyclical hour/weekday/month, weekend flag, lags 24/48/168h,
  rolling means (shifted, so no future leakage).
- Model: HistGradientBoostingRegressor. Split: last 14 days = test.
- Baseline: seasonal naive (same hour last week). Report MAE/RMSE/MAPE for both.

## Run
```bash
pip install -r requirements.txt
python -m app.model            # fetches real data, writes metrics.json + data_snapshot.csv
uvicorn app.main:app --reload  # /health /metrics /forecast/next-hour
streamlit run streamlit_app.py
pytest -q                      # offline tests, no network needed
docker build -t germany-energy-demand-forecast . && docker run -p 8000:8000 germany-energy-demand-forecast
```

## Results
Measured on real SMARD data, last 14 days held out (336 hours, incl. the
Christmas load drop), snapshot in `metrics.json`:

| Model | MAE | MAPE |
| --- | ---: | ---: |
| Gradient boosting | **3,535 MW** | **6.84%** |
| Seasonal naive (same hour last week) | 6,367 MW | 12.40% |

Mean test load was 53,298 MW. `/forecast/next-hour` builds features for the
timestamp one hour after the last observation (calendar features for that
future hour; lags/rolling means from observed load only) and returns both
`based_on_last_observation` and `forecast_for`.

## Limitations / next steps
Fixed-date German holidays + Christmas period are included; movable feasts, weather (temperature/wind/solar) and price features are not yet;
single national series, one-step-ahead framing. Next: add DWD/Open-Meteo
weather, German public holidays, quantile forecasts and backtesting over
multiple windows.
