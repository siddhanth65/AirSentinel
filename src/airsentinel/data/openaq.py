"""OpenAQ v3 ingestion (CPCB station data mirror) — PRIMARY real data route (Week 1).

OpenAQ v3 docs: https://docs.openaq.org/  (free API key required, set OPENAQ_API_KEY).
CPCB's own portal (app.cpcbccr.com advanced search) is the cross-check/backup source.

Output contract (so downstream code is stable): a long DataFrame with columns
    ['datetime', 'station_id', 'station_name', 'lat', 'lon',
     'pm25', 'pm10', 'no2', 'so2', 'co', 'o3']
hourly, localized to IST (Asia/Kolkata, tz-naive), with sentinel/invalid values left to
clean.clean_measurements to map to NaN.

API shape used (verified against docs.openaq.org, Jun 2026):
  - Auth header: ``X-API-Key: <key>``
  - GET /v3/locations?bbox=minLon,minLat,maxLon,maxLat&limit=1000&page=N
        results[].{id, name, coordinates:{latitude,longitude}, sensors:[{id, name,
                   parameter:{name, units}}]}
  - GET /v3/sensors/{id}/hours?datetime_from=ISO&datetime_to=ISO&limit=1000&page=N
        results[].{value, parameter:{name,units}, period:{datetimeFrom:{utc,local}}}

NOTE: this calls the live API; it is exercised the moment OPENAQ_API_KEY is set. Until a key
is available, scripts/run_baselines.py --synthetic provides the pipeline smoke test.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import requests

try:  # load .env if present (key lives there, gitignored)
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv optional
    pass

OPENAQ_BASE = "https://api.openaq.org/v3"
# OpenAQ parameter names -> our column names. We only keep these six pollutants.
PARAM_MAP = {
    "pm25": "pm25",
    "pm10": "pm10",
    "no2": "no2",
    "so2": "so2",
    "co": "co",
    "o3": "o3",
}
_PAGE_LIMIT = 1000
_SLEEP_S = 1.0  # stay under OpenAQ's ~60 req/min free-tier rate limit


def _headers(api_key: str | None) -> dict:
    api_key = api_key or os.getenv("OPENAQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAQ_API_KEY is not set. Get a free key at https://docs.openaq.org/ and put "
            "it in .env (OPENAQ_API_KEY=...) or export it. Until then use "
            "`python scripts/run_baselines.py --synthetic` for a pipeline smoke test."
        )
    return {"X-API-Key": api_key, "Accept": "application/json"}


_RETRY_CODES = (408, 425, 429, 500, 502, 503, 504)


def _get(url: str, params: dict, headers: dict, max_retries: int = 6) -> dict:
    """GET with backoff on transient HTTP codes and network errors."""
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=90)
        except requests.exceptions.RequestException as e:  # timeout / connection reset
            last_err = e
            wait = (attempt + 1) * 2.0
            print(f"[openaq] network error on {url} ({e}); retry in {wait:.0f}s")
            time.sleep(wait)
            continue
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in _RETRY_CODES:
            wait = (attempt + 1) * 2.0
            print(f"[openaq] {resp.status_code} on {url} — retry in {wait:.0f}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"[openaq] giving up on {url} after {max_retries} retries ({last_err})")


def fetch_delhi_stations(
    bbox: list[float] | None = None,
    api_key: str | None = None,
    parameters: list[str] | None = None,
    active_after: str | None = None,
    active_before: str | None = None,
) -> pd.DataFrame:
    """List CPCB CAAQMS stations (OpenAQ locations) within the Delhi bbox.

    Returns one row per *location* with columns
        [station_id, station_name, lat, lon, first, last, sensors]
    where `sensors` is a list of {sensor_id, parameter} dicts.

    OpenAQ keeps multiple location records per physical site across time, many of them
    long-decommissioned (e.g. 2016-2018 only). `first`/`last` are the location's coverage
    bounds (UTC); use active_after/active_before to keep only stations whose coverage
    overlaps your training window — this avoids wasting requests on dead sensors.

    Args:
        bbox: [W, S, E, N]; defaults to config geo.bbox.
        parameters: keep only sensors for these pollutant names (default: all six).
        active_after / active_before: ISO dates; keep stations whose coverage overlaps
            [active_after, active_before].
    """
    if bbox is None:
        from ..config import load_config

        bbox = load_config()["geo"]["bbox"]
    keep = set(parameters) if parameters else set(PARAM_MAP)
    headers = _headers(api_key)
    bbox_str = ",".join(str(x) for x in bbox)
    aa = pd.to_datetime(active_after, utc=True) if active_after else None
    ab = pd.to_datetime(active_before, utc=True) if active_before else None

    rows: list[dict] = []
    page = 1
    while True:
        data = _get(
            f"{OPENAQ_BASE}/locations",
            {"bbox": bbox_str, "limit": _PAGE_LIMIT, "page": page},
            headers,
        )
        results = data.get("results", [])
        if not results:
            break
        for loc in results:
            coords = loc.get("coordinates") or {}
            sensors = [
                {"sensor_id": s["id"], "parameter": s["parameter"]["name"]}
                for s in loc.get("sensors", [])
                if s.get("parameter", {}).get("name") in keep
            ]
            if not sensors:
                continue
            first = pd.to_datetime((loc.get("datetimeFirst") or {}).get("utc"), utc=True)
            last = pd.to_datetime((loc.get("datetimeLast") or {}).get("utc"), utc=True)
            # coverage-overlap filter: drop stations whose record misses the window
            if ab is not None and pd.notna(first) and first > ab:
                continue
            if aa is not None and pd.notna(last) and last < aa:
                continue
            rows.append(
                {
                    "station_id": loc["id"],
                    "station_name": loc.get("name"),
                    "lat": coords.get("latitude"),
                    "lon": coords.get("longitude"),
                    "first": first,
                    "last": last,
                    "sensors": sensors,
                }
            )
        if len(results) < _PAGE_LIMIT:
            break
        page += 1
        time.sleep(_SLEEP_S)

    if not rows:
        raise RuntimeError(
            f"[openaq] no stations match (bbox={bbox_str}, params={sorted(keep)}, "
            f"active_after={active_after}, active_before={active_before})"
        )
    print(f"[openaq] {len(rows)} stations (params={sorted(keep)}, window overlap applied)")
    return pd.DataFrame(rows)


def _fetch_sensor_hours(
    sensor_id: int,
    parameter: str,
    start: str,
    end: str,
    headers: dict,
) -> pd.DataFrame:
    """Pull precomputed hourly values for one sensor between start/end (ISO dates)."""
    out: list[dict] = []
    page = 1
    while True:
        data = _get(
            f"{OPENAQ_BASE}/sensors/{sensor_id}/hours",
            {
                "datetime_from": start,
                "datetime_to": end,
                "limit": _PAGE_LIMIT,
                "page": page,
            },
            headers,
        )
        results = data.get("results", [])
        if not results:
            break
        for r in results:
            period = r.get("period", {}) or {}
            dt_local = (period.get("datetimeFrom") or {}).get("local")
            out.append({"datetime": dt_local, parameter: r.get("value")})
        if len(results) < _PAGE_LIMIT:
            break
        page += 1
        time.sleep(_SLEEP_S)
    if not out:
        return pd.DataFrame(columns=["datetime", parameter])
    df = pd.DataFrame(out)
    # IST local string -> tz-naive IST timestamp
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(
        "Asia/Kolkata"
    ).dt.tz_localize(None)
    return df


def fetch_measurements(
    stations: pd.DataFrame,
    start: str,
    end: str,
    api_key: str | None = None,
    cache_dir: str | Path | None = "data/raw",
) -> pd.DataFrame:
    """Pull hourly measurements for all sensors on the given stations between start/end.

    `stations` is the DataFrame returned by fetch_delhi_stations (needs station_id, lat,
    lon, sensors). Returns the long DataFrame in the output contract above. Results are
    cached per station under cache_dir so re-runs (and judges reproducing) are cheap.
    """
    headers = _headers(api_key)
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    station_frames: list[pd.DataFrame] = []
    for st in stations.itertuples(index=False):
        cache_fp = cache / f"openaq_{st.station_id}_{start}_{end}.parquet" if cache else None
        if cache_fp is not None and cache_fp.exists():
            station_frames.append(pd.read_parquet(cache_fp))
            print(f"[openaq] cache hit station {st.station_id}")
            continue

        try:
            per_param: list[pd.DataFrame] = []
            for sensor in st.sensors:
                col = PARAM_MAP[sensor["parameter"]]
                sdf = _fetch_sensor_hours(sensor["sensor_id"], col, start, end, headers)
                if not sdf.empty:
                    per_param.append(sdf.set_index("datetime"))
        except Exception as e:  # one flaky station must not abort the whole pull
            print(f"[openaq] station {st.station_id}: FAILED ({e}); skipping")
            continue
        if not per_param:
            print(f"[openaq] station {st.station_id}: no data in window")
            continue

        merged = pd.concat(per_param, axis=1).sort_index().reset_index()
        # collapse duplicate columns (same pollutant from >1 sensor) by mean
        merged = merged.groupby("datetime", as_index=False).mean(numeric_only=True)
        merged.insert(1, "station_id", st.station_id)
        merged.insert(2, "station_name", st.station_name)
        merged.insert(3, "lat", st.lat)
        merged.insert(4, "lon", st.lon)
        if cache_fp is not None:
            merged.to_parquet(cache_fp, index=False)
        station_frames.append(merged)
        print(f"[openaq] station {st.station_id}: {len(merged)} hourly rows")

    if not station_frames:
        raise RuntimeError("[openaq] no measurements pulled for any station/window")

    df = pd.concat(station_frames, ignore_index=True)
    # ensure all six pollutant columns exist even if some stations lack a sensor
    for col in PARAM_MAP.values():
        if col not in df.columns:
            df[col] = pd.NA
    ordered = ["datetime", "station_id", "station_name", "lat", "lon", *PARAM_MAP.values()]
    return df[ordered].sort_values(["station_id", "datetime"]).reset_index(drop=True)


def save_station_coords(
    stations: pd.DataFrame,
    out_path: str | Path = "data/interim/delhi_station_coords.csv",
) -> Path:
    """Persist station_name -> lat/lon mapping from the OpenAQ fetch to a CSV.

    Used by cpcb_kaggle.load_cpcb_kaggle(coord_csv=...) to attach real coordinates to the
    Kaggle mirror's historical data (which has no coordinates) before graph construction.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    coords = (
        stations[["station_name", "lat", "lon"]]
        .dropna(subset=["lat", "lon"])
        .drop_duplicates("station_name")
    )
    coords.to_csv(out, index=False)
    print(f"[openaq] saved {len(coords)} station coords -> {out}")
    return out
