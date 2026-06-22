"""Satellite features via Google Earth Engine — Sentinel-5P NO2, MODIS AOD, VIIRS fire.

CLAUDE.md: this is the INNOVATION layer, built ONLY after the station-only model already
beats the baselines (Section 4, Section 6 Week 2). If GEE auth/quota eats >~1 day, ship
without it and label it as a stretch goal (Section 11).

Run `earthengine authenticate` once after install. Useful collections:
  - COPERNICUS/S5P_OFFL_L3_NO2   (tropospheric NO2 column)
  - MODIS/061/MCD19A2_GRANULES   (AOD)
  - FIRMS / VIIRS active fire     (stubble-burning signal for attribution)
"""
from __future__ import annotations

import pandas as pd


def init_ee() -> None:
    """Initialize Earth Engine. Raises a clear message if auth is missing."""
    try:
        import ee
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install earthengine-api, then `earthengine authenticate`") from e
    try:
        ee.Initialize()
    except Exception as e:
        raise RuntimeError(
            "Earth Engine not authenticated. Run `earthengine authenticate` first."
        ) from e


def fetch_s5p_no2(bbox: list[float], start: str, end: str) -> pd.DataFrame:
    """Mean tropospheric NO2 over the bbox per day. TODO(Week2)."""
    raise NotImplementedError("Implement S5P NO2 reduction over bbox (Week 2 — innovation layer).")


def fetch_modis_aod(bbox: list[float], start: str, end: str) -> pd.DataFrame:
    """MODIS AOD per day over bbox. TODO(Week2)."""
    raise NotImplementedError("Implement MODIS AOD pull (Week 2 — innovation layer).")


def fetch_viirs_fire(bbox: list[float], start: str, end: str) -> pd.DataFrame:
    """Active-fire pixel counts (stubble burning) per day. TODO(Week3 attribution)."""
    raise NotImplementedError("Implement VIIRS active-fire pull (Week 3 — attribution overlay).")
