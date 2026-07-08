"""Forensic regression tests — guard the three leakage/fairness fixes from the audit.

These lock in properties the headline's honesty depends on but that no prior test covered:
  (a) the ST-GNN's forecast for a target time uses only data <= (target - h): corrupting the
      test series strictly AFTER the target leaves that target's prediction unchanged (no
      future peek).
  (b) the satellite fire feature is temporally lagged one day (audit fix C1): hours of day D
      carry day D-1's regional count, never day D's own (intraday) count.
  (c) shared-mask scoring (audit fix C2): forecasters with different NaN patterns are scored
      on the intersection of their supports, not their own individual supports.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.data.satellite import attach_fire  # noqa: E402
from airsentinel.eval.harness import shared_support_mask  # noqa: E402


# --------------------------------------------------------------------------- #
# (a) no future peek in the ST-GNN                                             #
# --------------------------------------------------------------------------- #
def _toy_graph(node_ids):
    """Fully-connected inverse-distance-ish graph over the given nodes."""
    n = len(node_ids)
    src, dst, w = [], [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                src.append(i); dst.append(j); w.append(1.0)
    return {
        "node_ids": list(node_ids),
        "edge_index": np.array([src, dst], dtype=np.int64),
        "edge_weight": np.array(w, dtype=np.float32),
    }


def _toy_frame(stations, periods, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    t = pd.date_range("2020-01-01", periods=periods, freq="h")
    for s in stations:
        base = 100 + 40 * np.sin(np.arange(periods) * 2 * np.pi / 24)
        v = base + rng.normal(0, 5, periods)
        rows += [{"station_id": s, "datetime": d, "pm25": float(max(1.0, x))}
                 for d, x in zip(t, v)]
    return pd.DataFrame(rows)


def test_stgnn_no_future_peek():
    from airsentinel.models.stgnn import STGNNForecaster

    stations = ["S0", "S1", "S2"]
    df = _toy_frame(stations, periods=100)
    graph = _toy_graph(stations)
    cut = df["datetime"].sort_values().unique()[70]
    train = df[df["datetime"] < cut].copy()
    test = df[df["datetime"] >= cut].copy()

    cfg = {"hidden_dim": 8, "input_window_h": 6, "epochs": 1, "batch_size": 16,
           "device": "cpu", "early_stop_patience": 5, "tail_loss_beta": 0.0}
    model = STGNNForecaster(graph=graph, cfg=cfg)
    horizons = [2, 4]
    model.fit(train, horizons_h=horizons)

    pred_clean = model.predict(train, test, horizons)

    # pick a target time a third of the way into test (leaves later rows to corrupt)
    test_times = np.sort(test["datetime"].unique())
    target_t = pd.Timestamp(test_times[len(test_times) // 3])

    # corrupt EVERY test value strictly AFTER the target time
    test_corrupt = test.copy()
    future = pd.to_datetime(test_corrupt["datetime"]) > target_t
    test_corrupt.loc[future, "pm25"] = 9999.0
    assert future.sum() > 0, "need future rows to corrupt"

    pred_corrupt = model.predict(train, test_corrupt, horizons)

    # predictions for the chosen target time must be identical (window ends at target-h < target)
    target_rows = (pd.to_datetime(test["datetime"]) == target_t).to_numpy()
    checked = 0
    for h in horizons:
        a = pred_clean[h][target_rows]
        b = pred_corrupt[h][target_rows]
        finite = ~np.isnan(a)
        if finite.any():
            np.testing.assert_allclose(a[finite], b[finite], rtol=0, atol=0)
            checked += int(finite.sum())
    assert checked > 0, "no finite target predictions were compared (window too short?)"


# --------------------------------------------------------------------------- #
# (b) fire feature is lagged one day                                          #
# --------------------------------------------------------------------------- #
def test_fire_feature_is_lagged_one_day():
    fire = pd.DataFrame({
        "date": pd.to_datetime(["2019-11-01", "2019-11-02", "2019-11-03"]),
        "fire_count": [10.0, 20.0, 30.0],
    })
    df = pd.DataFrame({
        "station_id": ["S1", "S1", "S1"],
        "datetime": pd.to_datetime(
            ["2019-11-02 03:00", "2019-11-03 13:00", "2019-11-04 23:00"]
        ),
    })
    out = attach_fire(df, fire)
    # day D must carry day D-1's count (log1p): 2019-11-02 -> count for 11-01 = 10, etc.
    expected = np.log1p([10.0, 20.0, 30.0])
    np.testing.assert_allclose(out["fire"].to_numpy(), expected)


def test_fire_lag_is_not_same_day():
    # explicit anti-leak assertion: a day's fire must NOT equal that same day's own count
    fire = pd.DataFrame({
        "date": pd.to_datetime(["2019-11-01", "2019-11-02"]),
        "fire_count": [5.0, 500.0],
    })
    df = pd.DataFrame({
        "station_id": ["S1"],
        "datetime": pd.to_datetime(["2019-11-02 03:00"]),
    })
    out = attach_fire(df, fire)
    # 2019-11-02 03:00 gets 11-01's count (5), NOT 11-02's own 500 (the intraday leak)
    assert out["fire"].iloc[0] == np.log1p(5.0)
    assert out["fire"].iloc[0] != np.log1p(500.0)


# --------------------------------------------------------------------------- #
# (c) shared-mask scoring intersects supports                                 #
# --------------------------------------------------------------------------- #
def test_shared_support_mask_intersects():
    y = np.array([1.0, 2.0, 3.0, 4.0, np.nan, 6.0])
    preds = {
        "a": np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0]),   # NaN at idx 1
        "b": np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0]),   # NaN at idx 3
    }
    mask = shared_support_mask(y, preds)
    # valid only where y AND a AND b are all non-NaN: idx 0, 2, 5
    np.testing.assert_array_equal(mask, np.array([True, False, True, False, False, True]))


def test_shared_support_mask_scores_both_on_intersection():
    from airsentinel.eval.metrics import rmse

    y = np.array([10.0, 20.0, 30.0, 40.0])
    # forecaster A is perfect where defined but NaN at idx 0; B is off-by-10 but NaN at idx 3
    preds = {
        "A": np.array([np.nan, 20.0, 30.0, 40.0]),
        "B": np.array([0.0, 30.0, 40.0, np.nan]),
    }
    mask = shared_support_mask(y, preds)
    # intersection = idx 1, 2 (idx 0 excluded by A, idx 3 by B)
    np.testing.assert_array_equal(mask, np.array([False, True, True, False]))
    # both scored on the SAME two rows
    rA = rmse(y[mask], preds["A"][mask])   # perfect on idx 1,2 -> 0
    rB = rmse(y[mask], preds["B"][mask])   # off by 10 on idx 1,2 -> 10
    assert rA == 0.0
    assert rB == 10.0
