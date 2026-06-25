"""ERA5 meteorology loader via the Open-Meteo Historical Weather API.

CLAUDE.md Layer-1 spec lists ERA5 meteo (wind, temperature, RH, boundary-layer
height) as a core exogenous input. Air-quality swings are physically *driven* by
weather: wind disperses pollution, a low nocturnal boundary layer traps it. A model
that cannot see the weather cannot anticipate the change.

Source: Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api),
which serves ERA5 / ERA5-Land reanalysis from Copernicus ECMWF. Free, no API key,
non-commercial use. This is genuine ERA5 data, directly accessible per Hard
Constraint #5 (real, publicly accessible) — honest to cite as "ERA5 reanalysis via
Open-Meteo".

Times are requested in Asia/Kolkata (IST) on-the-hour so they join directly to the
CPCB station timestamps (also naive IST on-the-hour). Wind direction is encoded as
sin/cos to avoid the 0/360 degree discontinuity.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Open-Meteo variable name -> our short column name (continuous, z-scored downstream).
_VAR_MAP = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "rhum",
    "wind_speed_10m": "wspd",
    "surface_pressure": "pres",
    "precipitation": "prcp",
    "boundary_layer_height": "blh",
}
# wind_direction_10m is fetched separately and turned into wdir_sin / wdir_cos.
_HOURLY_VARS = list(_VAR_MAP.keys()) + ["wind_direction_10m"]

# Final meteo feature columns produced by this loader (consumed by the ST-GNN).
METEO_COLUMNS = list(_VAR_MAP.values()) + ["wdir_sin", "wdir_cos"]


def _fetch_station(lat: float, lon: float, start: str, end: str,
                   retries: int = 6) -> pd.DataFrame:
    """One Open-Meteo archive call -> hourly DataFrame for a single point (IST).

    Each call is heavy (multi-year x several variables), so Open-Meteo's per-minute
    request-weight limit trips easily. On HTTP 429 we wait a full minute for the
    window to reset before retrying.
    """
    params = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(_HOURLY_VARS),
        "timezone": "Asia/Kolkata",
    }
    last_err = "unknown"
    for attempt in range(retries):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=120)
            if r.status_code == 429:               # rate limited -> wait for window reset
                last_err = "HTTP 429 rate limit"
                print(f"[meteo]   429 rate-limited, waiting 60s "
                      f"(attempt {attempt + 1}/{retries})")
                time.sleep(60)
                continue
            r.raise_for_status()
            j = r.json()
            if "error" in j:
                raise RuntimeError(j.get("reason", j["error"]))
            h = j["hourly"]
            df = pd.DataFrame(h)
            df["datetime"] = pd.to_datetime(df["time"])  # naive IST on-the-hour
            df = df.drop(columns=["time"])
            return df
        except Exception as e:                     # noqa: BLE001 - retry any transient error
            last_err = repr(e)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo fetch failed after {retries} tries: {last_err}")


def load_meteo(
    coords: pd.DataFrame,           # columns: station_id, lat, lon
    start_date: str,                # "YYYY-MM-DD"
    end_date: str,                  # "YYYY-MM-DD" (inclusive)
    cache_dir: str | Path = "data/raw/meteo",
    polite_sec: float = 0.5,
) -> pd.DataFrame:
    """Fetch ERA5 hourly meteo per station, cached to disk, return a long DataFrame.

    Returns columns: station_id, datetime, + METEO_COLUMNS. One cache file per
    station so re-runs and partial failures are cheap to resume.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    coords = coords.dropna(subset=["lat", "lon"]).drop_duplicates("station_id")
    n = len(coords)
    for i, row in enumerate(coords.itertuples(index=False), start=1):
        sid = row.station_id
        cache_f = cache_dir / f"{sid}.parquet"
        if cache_f.exists():
            frames.append(pd.read_parquet(cache_f))
            continue
        print(f"[meteo] ({i}/{n}) fetching ERA5 for {sid} "
              f"({row.lat:.3f},{row.lon:.3f}) {start_date}->{end_date}")
        raw = _fetch_station(row.lat, row.lon, start_date, end_date)

        out = pd.DataFrame({"station_id": sid, "datetime": raw["datetime"]})
        for omk, col in _VAR_MAP.items():
            out[col] = pd.to_numeric(raw[omk], errors="coerce")
        wdir_rad = np.deg2rad(pd.to_numeric(raw["wind_direction_10m"], errors="coerce"))
        out["wdir_sin"] = np.sin(wdir_rad)
        out["wdir_cos"] = np.cos(wdir_rad)

        out.to_parquet(cache_f, index=False)
        frames.append(out)
        time.sleep(polite_sec)

    meteo = pd.concat(frames, ignore_index=True)
    print(f"[meteo] {meteo['station_id'].nunique()} stations | {len(meteo):,} rows | "
          f"{meteo['datetime'].min()} -> {meteo['datetime'].max()}")
    return meteo


def attach_meteo(df: pd.DataFrame, meteo: pd.DataFrame) -> pd.DataFrame:
    """Left-join meteo onto a long pollutant DataFrame by (station_id, datetime)."""
    before = len(df)
    merged = df.merge(meteo, on=["station_id", "datetime"], how="left")
    assert len(merged) == before, "meteo join changed row count"
    cov = merged["temp"].notna().mean() if "temp" in merged else 0.0
    print(f"[meteo] attached -> {cov*100:.1f}% of pollutant rows have meteo coverage")
    return merged
