"""Client for SMARD (Bundesnetzagentur) public chart-data API.

Filter 410 = Stromverbrauch: Gesamt (Netzlast) — total German grid load.
Data: Bundesnetzagentur | SMARD.de, CC BY 4.0. No API key required.
"""
import requests
import pandas as pd

BASE = "https://www.smard.de/app/chart_data"
FILTER_TOTAL_LOAD = 410

def fetch_load(weeks=26, region="DE", session=None):
    """Fetch the most recent `weeks` weekly chunks of hourly total load (MW)."""
    s = session or requests.Session()
    def get_json(url):
        last = None
        for attempt in range(4):
            try:
                r = s.get(url, timeout=60); r.raise_for_status(); return r.json()
            except Exception as e:  # transient network/timeout: retry with backoff
                last = e
                import time; time.sleep(2 ** attempt)
        raise last
    idx = get_json(f"{BASE}/{FILTER_TOTAL_LOAD}/{region}/index_hour.json")
    rows = []
    for ts in idx["timestamps"][-weeks:]:
        url = f"{BASE}/{FILTER_TOTAL_LOAD}/{region}/{FILTER_TOTAL_LOAD}_{region}_hour_{ts}.json"
        series = get_json(url)["series"]
        rows.extend((t, v) for t, v in series if v is not None)
    df = pd.DataFrame(rows, columns=["ts_ms", "load_mw"]).drop_duplicates("ts_ms")
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True).dt.tz_convert("Europe/Berlin")
    return df[["timestamp", "load_mw"]].sort_values("timestamp").reset_index(drop=True)
