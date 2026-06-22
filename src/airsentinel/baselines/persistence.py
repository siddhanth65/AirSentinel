"""Persistence baseline: forecast(t+h) = observed(t).

This is the number every model must beat. Build first, lock it, never touch it again.
The headline metric of the whole project is "% RMSE reduction vs persistence at 72h"
(CLAUDE.md Section 7).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class PersistenceForecaster:
    name = "persistence"

    def fit(self, train_df: pd.DataFrame) -> "PersistenceForecaster":
        # nothing to learn; present for harness interface symmetry.
        return self

    def predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        horizons_h: list[int],
        target_col: str = "pm25",
        time_step_h: int = 1,
    ) -> dict[int, np.ndarray]:
        """For each horizon h, prediction at row i is the observed value h steps back.

        Predictions are aligned row-for-row to `test_df`. When the data spans multiple
        stations (a `station_id` column), the h-step shift is computed *within each
        station* so one station's values never leak into another's forecast. The first
        h steps of each station borrow that station's last train observation.
        """
        has_station = "station_id" in test_df.columns
        # per-station last train value for carry-forward at the head of the test window
        if has_station and "station_id" in train_df.columns:
            last_train = (
                train_df.dropna(subset=[target_col])
                .groupby("station_id")[target_col]
                .last()
                .to_dict()
            )
        else:
            s = train_df[target_col].dropna()
            last_train = {None: float(s.iloc[-1]) if len(s) else np.nan}

        # group -> positional row indices within test_df (iloc order), so we can scatter
        # per-station predictions back into a row-aligned output array.
        n = len(test_df)
        if has_station:
            codes = test_df["station_id"].to_numpy()
            groups = [(k, np.where(codes == k)[0]) for k in pd.unique(codes)]
        else:
            groups = [(None, np.arange(n))]
        target = test_df[target_col].to_numpy(dtype=float)

        out: dict[int, np.ndarray] = {h: np.empty(n, dtype=float) for h in horizons_h}
        for h in horizons_h:
            steps = max(1, h // time_step_h)
            for key, pos in groups:
                vals = target[pos]
                pred = np.empty_like(vals)
                pred[:steps] = last_train.get(key, np.nan)
                pred[steps:] = vals[:-steps]
                out[h][pos] = pred
        return out
