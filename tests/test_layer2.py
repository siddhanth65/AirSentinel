"""Week 3 Layer 2 plumbing: AQI mapping, IDW robustness, JSON assembly."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.aqi import pm25_to_aqi_category, pm25_to_aqi_subindex  # noqa: E402
from airsentinel.grid.interpolate import idw_to_grid, make_grid  # noqa: E402
from airsentinel.attribution.schema import (  # noqa: E402
    GridCellForecast,
    SourceAttribution,
    build_layer2_json,
)


def test_aqi_category_boundaries():
    assert pm25_to_aqi_category(15) == "Good"
    assert pm25_to_aqi_category(45) == "Satisfactory"
    assert pm25_to_aqi_category(75) == "Moderate"
    assert pm25_to_aqi_category(100) == "Poor"
    assert pm25_to_aqi_category(200) == "Very Poor"
    assert pm25_to_aqi_category(300) == "Severe"
    # the 'Severe' band starts above 250 — must agree with the episode metric threshold
    assert pm25_to_aqi_category(251) == "Severe"
    assert pm25_to_aqi_category(250) == "Very Poor"


def test_aqi_category_handles_nan_and_zero():
    assert pm25_to_aqi_category(float("nan")) == "Unknown"
    assert pm25_to_aqi_category(0) == "Good"


def test_aqi_subindex_monotonic_and_clamped():
    assert pm25_to_aqi_subindex(0) == 0.0
    assert pm25_to_aqi_subindex(30) == pytest.approx(50.0)
    assert pm25_to_aqi_subindex(60) == pytest.approx(100.0)
    assert pm25_to_aqi_subindex(1000) == 500.0  # clamped above top breakpoint


def test_idw_drops_nan_stations():
    # one station has no forecast (NaN); IDW must ignore it, not return all-NaN
    slat = np.array([28.5, 28.6, 28.7])
    slon = np.array([77.1, 77.2, 77.3])
    svals = np.array([100.0, np.nan, 200.0])
    lat_g, lon_g = make_grid([77.0, 28.4, 77.4, 28.8], resolution_km=5.0)
    out = idw_to_grid(slat, slon, svals, lat_g, lon_g)
    assert np.isfinite(out).all()
    assert out.min() >= 100.0 - 1e-6 and out.max() <= 200.0 + 1e-6


def test_idw_all_nan_returns_all_nan():
    slat = np.array([28.5, 28.6])
    slon = np.array([77.1, 77.2])
    svals = np.array([np.nan, np.nan])
    lat_g, lon_g = make_grid([77.0, 28.4, 77.4, 28.8], resolution_km=5.0)
    out = idw_to_grid(slat, slon, svals, lat_g, lon_g)
    assert np.isnan(out).all()


def test_build_layer2_json_shape_and_deferred_attribution():
    slat = np.array([28.45, 28.75])
    slon = np.array([77.05, 77.30])
    horizons = [24, 48, 72]
    fc = {24: np.array([300.0, 80.0]), 48: np.array([260.0, 70.0]), 72: np.array([240.0, 60.0])}
    js = build_layer2_json(
        city="Delhi",
        target_datetime="2019-11-03 09:00:00",
        horizons_h=horizons,
        station_lat=slat,
        station_lon=slon,
        station_forecasts=fc,
        bbox=[77.0, 28.4, 77.4, 28.8],
        resolution_km=5.0,
    )
    payload = json.loads(js)
    assert payload["city"] == "Delhi"
    assert payload["is_simulated_replay"] is True
    assert len(payload["cells"]) > 0
    # one record per (cell, horizon)
    n_cells = len({(c["lat"], c["lon"]) for c in payload["cells"]})
    assert len(payload["cells"]) == n_cells * len(horizons)
    # attribution deferred -> null, never fabricated (Hard Constraint #3)
    assert all(c["attribution"] is None for c in payload["cells"])
    # AQI category present and consistent with the forecast value
    for c in payload["cells"]:
        assert c["forecast_aqi_category"] == pm25_to_aqi_category(c["forecast_pm25"])


def test_build_layer2_json_uses_attribution_fn_when_given():
    def attr_fn(zone_id, lat, lon, h):
        return SourceAttribution(0.5, 0.3, 0.2)

    js = build_layer2_json(
        city="Delhi",
        target_datetime="2019-11-03 09:00:00",
        horizons_h=[24],
        station_lat=np.array([28.45, 28.75]),
        station_lon=np.array([77.05, 77.30]),
        station_forecasts={24: np.array([300.0, 80.0])},
        bbox=[77.0, 28.4, 77.4, 28.8],
        resolution_km=5.0,
        attribution_fn=attr_fn,
    )
    payload = json.loads(js)
    assert all(c["attribution"] == {"meteorology": 0.5, "biomass_fire": 0.3,
                                    "traffic_industry": 0.2, "confidence": None}
               for c in payload["cells"])


def test_gridcell_attribution_defaults_none():
    cell = GridCellForecast(
        zone_id="g00_00", lat=28.5, lon=77.1, horizon_h=24,
        forecast_pm25=120.0, forecast_aqi_category="Very Poor",
    )
    assert cell.attribution is None
    assert cell.to_dict()["attribution"] is None
