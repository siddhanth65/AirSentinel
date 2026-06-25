"""Interpolate station forecasts to a 1km grid over Delhi (CLAUDE.md Layer 2 / Week 3).

IDW is the robust default. A learned interpolation head is a stretch goal only.
"""
from __future__ import annotations

import numpy as np


def make_grid(bbox: list[float], resolution_km: float = 1.0):
    """Return (lat_grid, lon_grid) meshgrid covering bbox at ~resolution_km spacing."""
    w, s, e, n = bbox
    # ~111 km per degree latitude; longitude scaled by cos(lat)
    dlat = resolution_km / 111.0
    mid_lat = (s + n) / 2.0
    dlon = resolution_km / (111.0 * np.cos(np.radians(mid_lat)))
    lats = np.arange(s, n, dlat)
    lons = np.arange(w, e, dlon)
    return np.meshgrid(lats, lons, indexing="ij")


def idw_to_grid(
    station_lat: np.ndarray,
    station_lon: np.ndarray,
    station_vals: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    power: float = 2.0,
) -> np.ndarray:
    """Inverse-distance-weighted interpolation of station values onto the grid.

    Returns an array shaped like lat_grid with interpolated forecast values.
    """
    station_lat = np.asarray(station_lat, dtype=float)
    station_lon = np.asarray(station_lon, dtype=float)
    station_vals = np.asarray(station_vals, dtype=float)
    # drop stations with no forecast this horizon, else a single NaN poisons every cell
    keep = ~np.isnan(station_vals)
    station_lat, station_lon, station_vals = station_lat[keep], station_lon[keep], station_vals[keep]

    flat_lat = lat_grid.ravel()
    flat_lon = lon_grid.ravel()
    out = np.full(flat_lat.shape, np.nan, dtype=float)
    if station_vals.size == 0:
        return out.reshape(lat_grid.shape)
    for idx in range(flat_lat.size):
        d = np.sqrt((station_lat - flat_lat[idx]) ** 2 + (station_lon - flat_lon[idx]) ** 2)
        if np.any(d < 1e-9):
            out[idx] = station_vals[np.argmin(d)]
        else:
            wgt = 1.0 / d ** power
            out[idx] = np.sum(wgt * station_vals) / np.sum(wgt)
    return out.reshape(lat_grid.shape)
