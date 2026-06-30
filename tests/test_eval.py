"""Tests for the eval spine — these guard the rules that keep the benchmark honest."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.eval.metrics import (  # noqa: E402
    rmse, mae, episode_rmse, pct_improvement, alarm_scores,
)
from airsentinel.eval.harness import temporal_split  # noqa: E402


def test_alarm_scores_precision_recall_f1():
    # events [T,T,F,F], alarms [T,F,T,F] -> tp=1, fp=1, fn=1
    s = alarm_scores(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
    assert s["f1"] == pytest.approx(0.5)


def test_alarm_scores_perfect():
    s = alarm_scores(np.array([1, 0, 1]), np.array([1, 0, 1]))
    assert s["precision"] == 1.0 and s["recall"] == 1.0 and s["f1"] == 1.0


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


def test_episode_rmse_only_scores_high_hours():
    yt = np.array([10.0, 300.0, 20.0, 400.0])   # two hours above the 250 threshold
    yp = np.array([10.0, 290.0, 999.0, 380.0])  # the calm-hour error (999) must be ignored
    # only positions 1 and 3 count: errors 10 and 20 -> rmse = sqrt((100+400)/2)
    assert episode_rmse(yt, yp, threshold=250.0) == pytest.approx(np.sqrt(250.0))


def test_episode_rmse_nan_when_no_episode():
    yt = np.array([10.0, 20.0, 30.0])
    yp = np.array([11.0, 19.0, 33.0])
    assert np.isnan(episode_rmse(yt, yp, threshold=250.0))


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
