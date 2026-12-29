# Learning notes — Germany Energy Demand Forecast
- SMARD two-step API: index_hour.json lists weekly chunk timestamps, then
  each chunk JSON holds [epoch_ms, value] pairs; trailing values can be null.
- Cyclical encoding (sin/cos) lets the model treat 23:00 and 00:00 as close.
- Lags 24/168 capture daily/weekly seasonality; rolling means must be
  shift(1) first or they leak the target.
- Always beat a seasonal-naive baseline before claiming a model is useful;
  MAPE puts error in business terms (% of load).
- Exercises: add weather + holidays; rolling-origin backtest; prediction
  intervals; forecast 24h ahead recursively vs direct multi-output.
