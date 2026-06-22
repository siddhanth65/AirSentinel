"""Tests for the eval spine — these guard the rules that keep the benchmark honest."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.eval.metrics import rmse, mae, pct_improvement  # noqa: E402
from airsentinel.eval.harness import temporal_split  # noqa: E402


def test_rmse_mae_basic():
    yt = np.array([1.0, 2.0, 3.0])
    yp = np.array([1.0, 2.0, 3.0])
    assert rmse(yt, yp) == 0.0
    assert mae(yt, yp) == 0.0


def test_metrics_ignore_nan():
    yt = np.array([1.0, np.nan, 3.0])
    yp = np.array([1.0, 100.0, 3.0])
    # the NaN position is dropped, so error is 0
    assert rmse(yt, yp) == 0.0


def test_pct_improvement_sign():
    # model error lower than baseline -> positive improvement
    assert pct_improvement(10.0, 6.0) == pytest.approx(40.0)


def test_temporal_split_is_ordered():
    df = pd.DataFrame(
        {"datetime": pd.date_range("2022-01-01", periods=10, freq="D"), "pm25": range(10)}
    )
    train, test = temporal_split(df, "2022-01-06")
    assert train["datetime"].max() < test["datetime"].min()  # no temporal leakage
    assert len(train) == 5 and len(test) == 5


def test_temporal_split_requires_datetime():
    df = pd.DataFrame({"pm25": range(5)})
    with pytest.raises(KeyError):
        temporal_split(df, "2022-01-01")
