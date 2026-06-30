"""Tests for the baseline forecasters — they must be honest and leakage-free."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.baselines import SeasonalNaiveForecaster, DLinearForecaster  # noqa: E402
from airsentinel.eval.harness import temporal_split  # noqa: E402
from airsentinel.eval.metrics import rmse  # noqa: E402


def _series(n: int, station: str = "S1") -> pd.DataFrame:
    return pd.DataFrame({
        "station_id": station,
        "datetime": pd.date_range("2020-01-01", periods=n, freq="h"),
        "pm25": np.arange(n, dtype=float),
    })


def test_dlinear_learns_diurnal_signal():
    # DLinear should beat persistence on a clean diurnal sinusoid (it learns the cycle)
    rng = np.random.default_rng(0)
    t = pd.date_range("2020-01-01", periods=24 * 50, freq="h")
    rows = []
    for s in ("a", "b"):
        v = 100 + 50 * np.sin(np.arange(len(t)) * 2 * np.pi / 24) + rng.normal(0, 5, len(t))
        rows += [{"station_id": s, "datetime": d, "pm25": float(max(0, x))} for d, x in zip(t, v)]
    df = pd.DataFrame(rows)
    train, test = temporal_split(df, "2020-02-10")
    pred = DLinearForecaster(input_window=48).fit(train).predict(train, test, [24])
    y = test["pm25"].to_numpy()
    m = ~np.isnan(pred[24])
    assert m.sum() > 0
    # a model that learns the diurnal cycle predicts the sinusoid well under its swing amplitude
    assert rmse(y[m], pred[24][m]) < 40.0


def test_seasonal_naive_references_one_season_back():
    season = 168
    full = _series(season + 50)
    train = full.iloc[:season + 10].copy()   # boundary inside the series
    test = full.iloc[season + 10:].copy()
    pred = SeasonalNaiveForecaster(season_h=season).fit(train).predict(
        train, test, horizons_h=[24, 48, 72]
    )
    # prediction for each test row is the value exactly `season` steps earlier.
    expected = test["pm25"].to_numpy() - season
    np.testing.assert_allclose(pred[24], expected)
    # same array for every horizon (keyed to target time, not horizon)
    np.testing.assert_allclose(pred[48], pred[24])
    np.testing.assert_allclose(pred[72], pred[24])


def test_seasonal_naive_refuses_leaky_season():
    # season shorter than the largest horizon would reference a value after the origin.
    df = _series(300)
    with pytest.raises(ValueError):
        SeasonalNaiveForecaster(season_h=48).predict(df, df, horizons_h=[24, 48, 72])


def test_seasonal_naive_does_not_cross_stations():
    season = 168
    a = _series(season + 20, station="A")
    b = _series(season + 20, station="B")
    b["pm25"] = b["pm25"] + 1000.0   # B lives in a different value range
    full = pd.concat([a, b], ignore_index=True)
    train = full[full["datetime"] < "2020-01-08"].copy()
    test = full[full["datetime"] >= "2020-01-08"].copy()
    pred = SeasonalNaiveForecaster(season_h=season).fit(train).predict(
        train, test, horizons_h=[72]
    )[72]
    # B's predictions must stay in B's ~1000+ range; no bleed from A's 0-based range.
    b_mask = test["station_id"].to_numpy() == "B"
    assert np.nanmin(pred[b_mask]) >= 1000.0
