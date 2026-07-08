"""Satellite signals for the attribution layer (CLAUDE.md Layer 2 / Week 3).

Two routes:
  - VIIRS active fire via **NASA FIRMS** (implemented below) -> the biomass-burning signal
    for source attribution. FIRMS needs only a free MAP_KEY (instant email signup), no
    OAuth and no Google Cloud project -- so it does NOT hit the GEE auth blocker CLAUDE.md
    warns about (Section 11). This is genuine satellite data, honest to cite.
  - Sentinel-5P NO2 / MODIS AOD via Google Earth Engine (stubs kept below) -- optional.
    For traffic/industry attribution we instead use the model's *station* NO2 feature, the
    canonical traffic tracer, so TROPOMI is redundant and left unimplemented.

FIRMS docs: https://firms.modaps.eosdis.nasa.gov/api/area/  (get a MAP_KEY for free).
Fire is a single REGIONAL daily series over the stubble belt NW of Delhi -- it is broadcast
to every station for that date (a regional driver), not a per-station value. Stated plainly
as a limitation in the docs.
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # pragma: no cover - dotenv optional
    pass

FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
# Standard-processing archive collection (covers 2012->present, incl. our 2015-2020 window).
DEFAULT_SOURCE = "VIIRS_SNPP_SP"


def _firms_chunk(map_key: str, source: str, area: str, day_range: int, start: str,
                 retries: int = 5) -> pd.DataFrame:
    """One FIRMS area-CSV call (<=10 days). Returns the parsed rows (may be empty)."""
    url = f"{FIRMS_URL}/{map_key}/{source}/{area}/{day_range}/{start}"
    last = "unknown"
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120)
            text = r.text or ""
            # FIRMS returns a plain-text error (not HTTP error) for bad key / over quota.
            if text.lstrip().lower().startswith(("invalid", "error", "you have exceeded")):
                raise RuntimeError(f"FIRMS: {text.strip()[:160]}")
            if r.status_code == 429:
                last = "HTTP 429"
                time.sleep(30)
                continue
            r.raise_for_status()
            if "latitude" not in text.splitlines()[0].lower():
                return pd.DataFrame()  # header-less / no detections in window
            df = pd.read_csv(io.StringIO(text))
            return df
        except Exception as e:  # noqa: BLE001
            last = repr(e)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"FIRMS fetch failed after {retries} tries ({start}): {last}")


def fetch_viirs_fire(
    region_bbox: list[float],          # [W, S, E, N] -- stubble belt NW of Delhi
    start: str,                        # "YYYY-MM-DD"
    end: str,                          # "YYYY-MM-DD" inclusive
    map_key: str | None = None,        # FIRMS MAP_KEY (else env FIRMS_MAP_KEY)
    source: str = DEFAULT_SOURCE,
    cache_dir: str | Path = "data/raw/firms",
    polite_sec: float = 0.4,
) -> pd.DataFrame:
    """Daily VIIRS active-fire over the region -> DataFrame[date, fire_count, fire_frp].

    Fetched in 10-day chunks over the full range, then reindexed to every calendar day
    (days with no detections -> 0). Cached to one parquet keyed by source+range.
    """
    map_key = map_key or os.getenv("FIRMS_MAP_KEY")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_f = cache_dir / f"{source}_{start}_{end}.parquet"
    if cache_f.exists():
        return pd.read_parquet(cache_f)
    if not map_key:
        raise RuntimeError(
            "No FIRMS MAP_KEY. Get a free key at https://firms.modaps.eosdis.nasa.gov/api/area/ "
            "and put FIRMS_MAP_KEY=... in .env (or pass map_key=)."
        )

    w, s, e, n = region_bbox
    area = f"{w},{s},{e},{n}"
    chunk_days = 5  # FIRMS area API caps day_range at 5
    starts = pd.date_range(start, end, freq=f"{chunk_days}D")
    print(f"[firms] {source} fire over [{area}] {start}->{end}: {len(starts)} chunks")
    parts: list[pd.DataFrame] = []
    for i, d in enumerate(starts, start=1):
        ds = d.strftime("%Y-%m-%d")
        chunk = _firms_chunk(map_key, source, area, chunk_days, ds)
        if not chunk.empty:
            parts.append(chunk)
        if i % 25 == 0:
            print(f"[firms]   {i}/{len(starts)} chunks ({sum(len(p) for p in parts):,} detections)")
        time.sleep(polite_sec)

    full = pd.date_range(start, end, freq="D")
    if parts:
        det = pd.concat(parts, ignore_index=True)
        det["acq_date"] = pd.to_datetime(det["acq_date"])
        frp_col = "frp" if "frp" in det.columns else None
        agg = {"fire_count": ("acq_date", "size")}
        if frp_col:
            agg["fire_frp"] = (frp_col, "sum")
        daily = det.groupby("acq_date").agg(**agg).reset_index().rename(columns={"acq_date": "date"})
    else:
        daily = pd.DataFrame({"date": [], "fire_count": [], "fire_frp": []})

    daily = (
        daily.set_index("date").reindex(full, fill_value=0.0)
        .rename_axis("date").reset_index()
    )
    if "fire_frp" not in daily.columns:
        daily["fire_frp"] = 0.0
    daily.to_parquet(cache_f, index=False)
    print(f"[firms] {int((daily['fire_count'] > 0).sum())}/{len(daily)} days with fire | "
          f"peak {int(daily['fire_count'].max())} detections/day -> {cache_f}")
    return daily


def attach_fire(df: pd.DataFrame, fire: pd.DataFrame) -> pd.DataFrame:
    """Broadcast the regional daily fire count onto every (station,hour) of that date,
    LAGGED BY ONE DAY (hours of date D receive date D-1's regional count).

    Adds one column `fire` = log1p(fire_count) (tame scale; same value for all stations on
    a given day -- a regional exogenous driver). Days outside the fetched range -> 0.

    Why the 1-day lag: VIIRS SNPP has ~01:30 and ~13:30 local overpasses, so date D's *daily*
    detection count is only complete after day D has ended. Broadcasting it to every hour of D
    would leak the ~13:30 overpass into a forecast issued at, e.g., 03:00 on D -- an intraday
    future peek (audit defect C1). Attaching D-1's fully-past count to day D removes that leak
    and makes the "only past inputs are fed" claim true for the fire channel too. The lag is
    applied here at attach time; the raw FIRMS cache (keyed by fetch range) is unaffected.
    """
    f = fire.copy()
    # +1 day: date D-1's count is re-labelled D, so day-D rows pick up D-1's (fully past) count.
    f["date"] = pd.to_datetime(f["date"]).dt.normalize() + pd.Timedelta(days=1)
    out = df.copy()
    out["date"] = pd.to_datetime(out["datetime"]).dt.normalize()
    merged = out.merge(f[["date", "fire_count"]], on="date", how="left")
    merged["fire"] = np.log1p(merged["fire_count"].fillna(0.0))
    cov = (merged["fire_count"].notna()).mean()
    merged = merged.drop(columns=["date", "fire_count"])
    print(f"[firms] attached fire -> {cov*100:.1f}% of rows in fire date-range")
    return merged


# --- Optional Google Earth Engine route (unused; kept for the stretch path) ------------ #

def init_ee() -> None:
    """Initialize Earth Engine. Raises a clear message if auth is missing."""
    try:
        import ee
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install earthengine-api, then `earthengine authenticate`") from e
    try:
        ee.Initialize()
    except Exception as e:
        raise RuntimeError("Earth Engine not authenticated. Run `earthengine authenticate`.") from e


def fetch_s5p_no2(bbox: list[float], start: str, end: str) -> pd.DataFrame:
    """TROPOMI NO2 via GEE. Unused — station NO2 is our traffic tracer (see module docstring)."""
    raise NotImplementedError("Station NO2 feature covers the traffic bucket; TROPOMI not needed.")


def fetch_modis_aod(bbox: list[float], start: str, end: str) -> pd.DataFrame:
    """MODIS AOD via GEE. Optional stretch; not wired into attribution."""
    raise NotImplementedError("MODIS AOD not wired (optional stretch).")
