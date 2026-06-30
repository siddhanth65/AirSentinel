"""DLinear baseline (Zeng et al., AAAI 2023): series decomposition + linear, direct multi-step.

A deliberately simple, strong baseline. The point (CLAUDE.md / MODEL_ROADMAP): if a one-layer
linear model on a decomposed window rivals the ST-GNN, the graph/temporal machinery isn't
earning its keep. DLinear is channel-independent (one shared linear map across stations) and
fit in CLOSED FORM (ridge regression) per horizon — no GPU, deterministic, seconds to fit.

Decomposition: trend = moving average (kernel), seasonal = window - trend. Forecast =
W_trend · trend + W_seasonal · seasonal (+ bias), one (W, b) per horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _moving_avg(W: np.ndarray, k: int) -> np.ndarray:
    """Row-wise moving average with edge padding. W:[n,L], odd k -> output [n,L]."""
    pad = k // 2
    Wp = np.pad(W, ((0, 0), (pad, pad)), mode="edge")
    c = np.cumsum(Wp, axis=1)
    c = np.hstack([np.zeros((W.shape[0], 1)), c])
    return (c[:, k:] - c[:, :-k]) / k


class DLinearForecaster:
    name = "dlinear"

    def __init__(self, input_window: int = 72, kernel: int = 25, ridge: float = 1.0,
                 max_fit_windows: int = 120_000):
        self.L = int(input_window)
        self.kernel = int(kernel) | 1  # force odd
        self.ridge = float(ridge)
        # cap training windows (a 145-param linear fit needs few; bounds memory/time)
        self.max_fit_windows = int(max_fit_windows)
        self._train: pd.DataFrame | None = None

    def fit(self, train_df: pd.DataFrame) -> "DLinearForecaster":
        self._train = train_df
        return self

    def _features(self, windows: np.ndarray) -> np.ndarray:
        """[n,L] windows -> [n, 2L] design matrix [seasonal | trend]."""
        trend = _moving_avg(windows, self.kernel)
        seasonal = windows - trend
        return np.hstack([seasonal, trend])

    def _station_series(self, df: pd.DataFrame, sids, target_col):
        """Per-station hourly arrays + a datetime->index map on a shared hourly grid."""
        t_index = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq="h")
        t_map = {t: i for i, t in enumerate(t_index)}
        arr = {}
        for s, g in df.groupby("station_id"):
            if s not in sids:
                continue
            ser = (g.set_index("datetime")[target_col].reindex(t_index)).to_numpy(dtype=float)
            arr[s] = ser
        return arr, t_index, t_map

    def predict(self, train_df, test_df, horizons_h, target_col="pm25", time_step_h=1):
        combined = pd.concat([train_df, test_df], ignore_index=True)
        sids = set(test_df["station_id"].unique())
        arr, t_index, t_map = self._station_series(combined, sids, target_col)
        n_train = len(train_df)
        train_end = pd.to_datetime(train_df["datetime"]).max()

        # --- assemble training windows (fit only on the train period) ---
        out: dict[int, np.ndarray] = {h: np.full(len(test_df), np.nan) for h in horizons_h}
        test_sids = test_df["station_id"].to_numpy()
        test_dts = pd.to_datetime(test_df["datetime"])

        for h in horizons_h:
            steps = max(1, h // time_step_h)
            # stride positions so the pooled window count stays near max_fit_windows
            n_train_pos = max(1, (np.searchsorted(t_index, train_end) - self.L) * len(arr))
            stride = max(1, n_train_pos // self.max_fit_windows)
            Xf, yf = [], []
            for s, ser in arr.items():
                T = len(ser)
                # window-end positions p where target p+steps is within the TRAIN period
                for p in range(self.L - 1, T - steps, stride):
                    if t_index[p + steps] > train_end:
                        break
                    w = ser[p - self.L + 1: p + 1]
                    tgt = ser[p + steps]
                    if np.isnan(w).any() or np.isnan(tgt):
                        continue
                    Xf.append(w)
                    yf.append(tgt)
            if not Xf:
                continue
            Xw = np.asarray(Xf)
            X = self._features(Xw)
            X = np.hstack([X, np.ones((X.shape[0], 1))])          # bias
            y = np.asarray(yf)
            # ridge closed form: (X'X + λI)^-1 X'y
            A = X.T @ X + self.ridge * np.eye(X.shape[1])
            W = np.linalg.solve(A, X.T @ y)

            # --- predict test rows (window ends at target - h) ---
            for i, (s, dt) in enumerate(zip(test_sids, test_dts)):
                ser = arr.get(s)
                if ser is None:
                    continue
                pe = t_map.get(dt - pd.Timedelta(hours=h))
                if pe is None or pe < self.L - 1:
                    continue
                w = ser[pe - self.L + 1: pe + 1]
                if np.isnan(w).any():
                    w = np.where(np.isnan(w), np.nanmean(w) if not np.all(np.isnan(w)) else 0.0, w)
                feat = self._features(w[None, :])
                feat = np.hstack([feat, np.ones((1, 1))])
                out[h][i] = float((feat @ W).item())
        return out
