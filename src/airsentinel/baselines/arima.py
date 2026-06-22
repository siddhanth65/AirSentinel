"""ARIMA baseline — per-station univariate ARIMA (CLAUDE.md Section 4 / Week 1).

Fixed order from config by default (fast, reproducible); auto-search is a time-permitting
upgrade. This is the second mandatory baseline; the ST-GNN must beat both persistence and
this before any number goes in the deck.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.arima.model import ARIMA as _SMARIMA
    _HAVE_SM = True
except Exception:  # pragma: no cover - statsmodels optional until Week 1
    _HAVE_SM = False


class ARIMAForecaster:
    name = "arima"

    def __init__(self, order: tuple[int, int, int] = (2, 0, 2), min_train: int = 100):
        self.order = tuple(order)
        self.min_train = min_train  # stations with fewer train points are skipped (NaN)

    def fit(self, train_df: pd.DataFrame, target_col: str = "pm25") -> "ARIMAForecaster":
        # ARIMA is refit per station inside predict (each station is its own series);
        # there is nothing to fit globally. Present for harness interface symmetry.
        if not _HAVE_SM:
            raise ImportError("statsmodels required for ARIMA baseline (pip install statsmodels)")
        return self

    def predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        horizons_h: list[int],
        target_col: str = "pm25",
    ) -> dict[int, np.ndarray]:
        """Per-station univariate ARIMA. For each station we fit on its train series and
        forecast its test span once; every horizon reads off that same forward path
        (rolling 1-step refit is too expensive for a baseline — documented simplification,
        CLAUDE.md Section 4). Predictions are scattered back row-aligned to test_df.
        """
        if not _HAVE_SM:
            raise ImportError("statsmodels required for ARIMA baseline (pip install statsmodels)")

        n = len(test_df)
        has_station = "station_id" in test_df.columns and "station_id" in train_df.columns
        if has_station:
            codes = test_df["station_id"].to_numpy()
            stations = pd.unique(codes)
        else:
            codes = np.zeros(n)
            stations = [0]

        out: dict[int, np.ndarray] = {h: np.full(n, np.nan, dtype=float) for h in horizons_h}
        for st in stations:
            test_pos = np.where(codes == st)[0]
            if test_pos.size == 0:
                continue
            if has_station:
                tr = train_df.loc[train_df["station_id"] == st, target_col]
            else:
                tr = train_df[target_col]
            series = tr.astype(float).interpolate().dropna()
            if len(series) < self.min_train:
                continue  # leave NaN -> dropped by the metrics layer
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = _SMARIMA(series, order=self.order).fit()
                fc = np.asarray(fitted.forecast(steps=test_pos.size), dtype=float)
            except Exception as e:  # pragma: no cover - per-station robustness
                print(f"[arima] station {st} fit failed ({e}); skipping")
                continue
            for h in horizons_h:
                out[h][test_pos] = fc
        return out
