"""ARIMA baseline — per-station univariate ARIMA (CLAUDE.md Section 4 / Week 1).

Fixed order from config by default (fast, reproducible); auto-search is a time-permitting
upgrade. This is the second mandatory baseline; the ST-GNN must beat both persistence and
this before any number goes in the deck.

Horizon-resolved h-step forecasts, re-anchored at every test origin, WITHOUT refitting per
origin (audit fix C3). We fit SARIMAX once per station on TRAIN only to get the parameters,
then run a single fixed-parameter Kalman pass over the combined train+test series to obtain
the one-step-ahead residuals at every origin. From those we roll the ARMA(p,q) difference
equation forward h steps analytically. This is a genuine, computationally cheap, re-anchored
h-step forecast (no leakage: params are train-only; each origin's forecast uses only data up
to that origin), so RMSE now differs across horizons instead of collapsing to the train mean.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX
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

    # ------------------------------------------------------------------ #
    # h-step ARMA recursion                                                #
    # ------------------------------------------------------------------ #
    def _forecast_paths(
        self,
        y: np.ndarray,       # observed series (train+test) on a dense hourly grid, may contain NaN
        eps: np.ndarray,     # one-step-ahead residuals from the fixed-param Kalman filter
        params: dict,        # {"const","ar":[phi1,..],"ma":[th1,..]}
        max_h: int,
    ) -> np.ndarray:
        """Vectorized h-step-ahead ARMA(p,q) forecast at EVERY origin t.

        Returns yhat[t, k] = forecast made at origin t for k steps ahead (k=1..max_h),
        using the difference equation
            yhat[t,1] = c + phi1*y[t] + phi2*y[t-1] + th1*eps[t] + th2*eps[t-1]
            yhat[t,2] = c + phi1*yhat[t,1] + phi2*y[t]        + th2*eps[t]
            yhat[t,k] = c + phi1*yhat[t,k-1] + phi2*yhat[t,k-2]   (k >= 3, MA terms decayed out)
        generalised to arbitrary AR/MA order. Origins whose required lag inputs are NaN emit NaN.

        Intercept convention: SARIMAX(trend='c') places the intercept in the STATE equation,
        i.e. it IS the additive constant of the difference equation above (empirically
        verified: yhat[t,1] reproduces res.fittedvalues[t+1] exactly). It is NOT the process
        mean -- the implied mean is c / (1 - sum(phi)).
        """
        n = len(y)
        c = float(params.get("const", 0.0))                   # additive difference-eq constant
        phi = np.asarray(params.get("ar", []), dtype=float)   # [phi1, phi2, ...]
        th = np.asarray(params.get("ma", []), dtype=float)    # [th1, th2, ...]
        p = len(phi)
        q = len(th)

        yhat = np.full((n, max_h), np.nan, dtype=float)
        # y_ext[t, j] = y[t - j] (j=0..p-1); NaN where out of range -> propagates NaN forecast.
        # eps missing (NaN) is treated as 0 shock contribution but we still require lag y present.
        for k in range(1, max_h + 1):
            acc = np.full(n, c, dtype=float)
            # AR terms
            for j in range(1, p + 1):
                # value j steps before target (t + k): forecast if k-j >= 1 else observed y
                if k - j >= 1:
                    prev = np.full(n, np.nan)
                    prev[:] = yhat[:, k - j - 1]  # already-computed k-j horizon
                else:
                    shift = j - k  # observed y[t - (j-k)]
                    prev = np.full(n, np.nan)
                    if shift == 0:
                        prev = y.copy()
                    elif shift < n:
                        prev[shift:] = y[:-shift]
                acc = acc + phi[j - 1] * prev
            # MA terms only survive while the shock is within the forecast horizon: eps known
            # up to origin t (index t), i.e. contributes to step k only if k <= i where the
            # shock is eps[t + 1 - i]. For k-step: term th_i * eps[t + k - i] survives iff k - i < 1
            # -> i > k-1 -> only i >= k contribute (future shocks are 0 in expectation).
            for i in range(1, q + 1):
                if i >= k:  # eps[t + k - i] with k - i <= 0 -> known residual at/before origin
                    lag = i - k  # eps[t - lag]
                    e = np.full(n, np.nan)
                    if lag == 0:
                        e = eps.copy()
                    elif lag < n:
                        e[lag:] = eps[:-lag]
                    e = np.nan_to_num(e, nan=0.0)  # missing residual -> 0 shock
                    acc = acc + th[i - 1] * e
            yhat[:, k - 1] = acc
        return yhat

    def predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        horizons_h: list[int],
        target_col: str = "pm25",
    ) -> dict[int, np.ndarray]:
        """Per-station horizon-resolved h-step ARIMA, re-anchored at every test origin.

        For each station: fit SARIMAX(order, trend='c') on TRAIN ONLY to get params, then run
        a single fixed-parameter Kalman pass (`filter(train_params)`) over the full train+test
        series to get one-step-ahead residuals at every timestamp. The ARMA difference equation
        is rolled h steps forward at each origin analytically. Prediction for a test row at time
        T uses origin T-h (same convention as persistence.py). No refit per origin, no leakage.
        """
        if not _HAVE_SM:
            raise ImportError("statsmodels required for ARIMA baseline (pip install statsmodels)")

        n = len(test_df)
        has_station = "station_id" in test_df.columns and "station_id" in train_df.columns
        if has_station:
            test_codes = test_df["station_id"].to_numpy()
            stations = pd.unique(test_codes)
        else:
            test_codes = np.zeros(n)
            stations = [0]

        out: dict[int, np.ndarray] = {h: np.full(n, np.nan, dtype=float) for h in horizons_h}
        max_h = max(horizons_h)
        p_ar, d_ord, q_ma = self.order
        test_dt_all = pd.to_datetime(test_df["datetime"]).to_numpy()  # for vectorized alignment

        for st in stations:
            test_pos = np.where(test_codes == st)[0]
            if test_pos.size == 0:
                continue

            # --- build a dense hourly train series and a combined train+test series ---
            if has_station:
                tr = train_df.loc[train_df["station_id"] == st, ["datetime", target_col]]
                te = test_df.loc[test_df["station_id"] == st, ["datetime", target_col]]
            else:
                tr = train_df[["datetime", target_col]]
                te = test_df[["datetime", target_col]]

            tr = tr.dropna(subset=["datetime"]).sort_values("datetime")
            te = te.dropna(subset=["datetime"]).sort_values("datetime")
            tr_series = tr.set_index("datetime")[target_col].astype(float)
            # fit needs a gap-free-enough series; interpolate short gaps then drop leading NaN
            fit_series = tr_series.interpolate().dropna()
            if len(fit_series) < self.min_train:
                continue  # leave NaN -> dropped by the metrics layer

            # --- 1) fit on TRAIN only to get parameters ---
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    # keep statsmodels' default enforce_stationarity/invertibility=True:
                    # a non-invertible MA fit would break the resid-based difference-equation
                    # recursion below (the innovations algebra only holds for invertible MA).
                    mod_tr = _SARIMAX(fit_series.to_numpy(), order=self.order, trend="c")
                    res_tr = mod_tr.fit(disp=False)
                train_params = res_tr.params
                pname = mod_tr.param_names
            except Exception as e:  # pragma: no cover - per-station robustness
                print(f"[arima] station {st} fit failed ({e}); skipping")
                continue

            # extract intercept + AR/MA coefficients from the fitted params by name
            const = 0.0
            ar_coef = [0.0] * p_ar
            ma_coef = [0.0] * q_ma
            for nm, val in zip(pname, train_params):
                low = nm.lower()
                if low in ("const", "intercept", "trend.const"):
                    const = float(val)
                elif low.startswith("ar.l"):
                    ar_coef[int(low.split("ar.l")[1]) - 1] = float(val)
                elif low.startswith("ma.l"):
                    ma_coef[int(low.split("ma.l")[1]) - 1] = float(val)
            params = {"const": const, "ar": ar_coef, "ma": ma_coef}

            # --- 2) fixed-param Kalman pass over the combined train+test series ---
            # dense hourly grid spanning train start -> test end so origin T-h lands on a real row
            full_index = pd.date_range(
                min(tr_series.index.min(), te.set_index("datetime").index.min())
                if len(te) else tr_series.index.min(),
                te["datetime"].max() if len(te) else tr_series.index.max(),
                freq="h",
            )
            y_full = pd.concat([
                tr_series,
                te.set_index("datetime")[target_col].astype(float),
            ])
            y_full = y_full[~y_full.index.duplicated(keep="last")].reindex(full_index)
            y_arr = y_full.to_numpy(dtype=float)
            # the filter needs a finite endog; interpolate for the Kalman residuals only
            y_filt = pd.Series(y_arr, index=full_index).interpolate().bfill().ffill().to_numpy()

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mod_full = _SARIMAX(y_filt, order=self.order, trend="c")
                    res_full = mod_full.filter(train_params)  # FIXED train params, single pass
                eps = np.asarray(res_full.resid, dtype=float)  # one-step-ahead residuals
            except Exception as e:  # pragma: no cover
                print(f"[arima] station {st} filter failed ({e}); skipping")
                continue

            # --- 3) analytic h-step forecast at every origin, mask NaN-lag origins ---
            # use the TRUE observed y (with NaN) for the AR recursion inputs so an origin
            # whose recent value is missing yields NaN (matches persistence's honest gaps).
            yhat = self._forecast_paths(y_arr, eps, params, max_h)

            # --- 4) align to test rows (vectorized): target T uses origin T-h ---
            # position of each origin in the dense full_index via a searchsorted lookup.
            grid = full_index.to_numpy()
            g0 = grid[0]
            step = np.timedelta64(1, "h")
            targets = test_dt_all[test_pos]  # this station's test target datetimes
            for h in horizons_h:
                origins = targets - np.timedelta64(h, "h")
                # exact integer offset into the hourly grid (grid is gap-free hourly)
                oi = ((origins - g0) / step).astype("int64")
                in_range = (oi >= 0) & (oi < len(grid))
                col = yhat[:, h - 1] if h - 1 < yhat.shape[1] else np.full(len(grid), np.nan)
                vals = np.full(test_pos.size, np.nan)
                vals[in_range] = col[oi[in_range]]
                out[h][test_pos] = vals
        return out
