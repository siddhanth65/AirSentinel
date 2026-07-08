"""The Layer 2 -> Layer 3 contract (CLAUDE.md Section 4).

This structured JSON is the ONLY interface the agent may read from. Every number the
agent emits must be traceable to a field here (Hard Constraint #3). Defining the schema
explicitly is what keeps the agent honest.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class SourceAttribution:
    """Per-cell source breakdown from gradient-based attribution. Fractions sum ~1.0.

    `confidence` in [0,1] is an MC-dropout agreement score (1 = the buckets were stable across
    dropout samples; low = the split is uncertain). None if not computed.
    """
    meteorology: float
    biomass_fire: float
    traffic_industry: float
    confidence: float | None = None

    def normalized(self) -> "SourceAttribution":
        total = self.meteorology + self.biomass_fire + self.traffic_industry
        if total <= 0:
            return self
        return SourceAttribution(
            self.meteorology / total, self.biomass_fire / total,
            self.traffic_industry / total, self.confidence,
        )


@dataclass
class GridCellForecast:
    zone_id: str
    lat: float
    lon: float
    horizon_h: int
    forecast_pm25: float
    forecast_aqi_category: str
    # None = attribution deferred (no source signals wired yet). NEVER fabricate it
    # (Hard Constraint #3) -- a null here is honest; an invented split would not be.
    attribution: SourceAttribution | None = None
    uncertainty: float | None = None  # optional; include if model exposes it
    # Split-conformal outputs (uncertainty/conformal.py): calibrated probability the true value
    # exceeds the 'Severe' 250 µg/m³ threshold, and a 90% prediction interval [lo, hi]. None if
    # no calibrator was supplied. This is the alarm as a *probability*, not a yes/no.
    exceedance_prob_250: float | None = None
    pi90_low: float | None = None
    pi90_high: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class Layer2Output:
    """Top-level object handed to the agent. Self-describing + provenance-stamped."""
    city: str
    generated_for_datetime: str
    is_simulated_replay: bool  # MUST be true if demo replays historical data (Honesty rule)
    cells: list[GridCellForecast] = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        payload = {
            "city": self.city,
            "generated_for_datetime": self.generated_for_datetime,
            "is_simulated_replay": self.is_simulated_replay,
            "cells": [c.to_dict() for c in self.cells],
        }
        return json.dumps(payload, indent=indent)


def build_layer2_json(
    *,
    city: str,
    target_datetime: str,
    horizons_h: list[int],
    station_lat,
    station_lon,
    station_forecasts: dict[int, "object"],
    bbox: list[float],
    resolution_km: float = 1.0,
    idw_power: float = 2.0,
    is_simulated_replay: bool = True,
    attribution_fn=None,
    calibrator=None,
    severe_threshold: float = 250.0,
    indent: int = 2,
) -> str:
    """Assemble the Layer 2 JSON from per-station forecasts (CLAUDE.md Layer 2 / Week 3).

    For each horizon, IDW-interpolate the station forecasts onto a ~`resolution_km` grid
    over `bbox`, then emit one GridCellForecast per (cell, horizon) with its CPCB AQI
    category.

    `station_forecasts` maps horizon_h -> array of PM2.5 (one per station, aligned with
    `station_lat`/`station_lon`). `attribution_fn(zone_id, lat, lon, horizon_h)` may return
    a SourceAttribution; if it is None (the default) attribution is left null -- honest
    deferral, never a fabricated split (Hard Constraint #3).
    """
    import numpy as np

    from ..aqi import pm25_to_aqi_category
    from ..grid.interpolate import idw_to_grid, make_grid

    station_lat = np.asarray(station_lat, dtype=float)
    station_lon = np.asarray(station_lon, dtype=float)
    lat_grid, lon_grid = make_grid(bbox, resolution_km)

    grids = {
        h: idw_to_grid(
            station_lat, station_lon, np.asarray(station_forecasts[h], dtype=float),
            lat_grid, lon_grid, power=idw_power,
        )
        for h in horizons_h
    }

    out = Layer2Output(
        city=city,
        generated_for_datetime=target_datetime,
        is_simulated_replay=is_simulated_replay,
    )
    rows, cols = lat_grid.shape
    for i in range(rows):
        for j in range(cols):
            lat = float(lat_grid[i, j])
            lon = float(lon_grid[i, j])
            zone_id = f"g{i:02d}_{j:02d}"
            for h in horizons_h:
                raw_val = float(grids[h][i, j])
                # round first, then derive the category from the SAME stored value so the
                # (forecast_pm25, forecast_aqi_category) pair is always self-consistent.
                val = None if np.isnan(raw_val) else round(raw_val, 1)
                attr = attribution_fn(zone_id, lat, lon, h) if attribution_fn else None
                exc = pl = ph = None
                if calibrator is not None and val is not None:
                    exc = round(calibrator.exceedance_prob(val, h, severe_threshold), 3)
                    lo, hi = calibrator.interval(val, h, alpha=0.1)
                    pl, ph = round(lo, 1), round(hi, 1)
                out.cells.append(
                    GridCellForecast(
                        zone_id=zone_id,
                        lat=round(lat, 5),
                        lon=round(lon, 5),
                        horizon_h=h,
                        forecast_pm25=val,
                        forecast_aqi_category=pm25_to_aqi_category(
                            float("nan") if val is None else val
                        ),
                        attribution=attr,
                        exceedance_prob_250=exc,
                        pi90_low=pl,
                        pi90_high=ph,
                    )
                )
    return out.to_json(indent=indent)
