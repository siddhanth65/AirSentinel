"""Seasonal-naive baseline: forecast(T) = observed value one season earlier, y(T - S).

Default season S = 168h (one week), so the prediction for a target time T is the value
at the same weekday-and-hour the previous week.

Why weekly and not daily? At our 24/48/72h horizons (all multiples of the 24h diurnal
cycle) plain persistence already lands on the same hour-of-day, so a 24h-season naive
would collapse exactly onto persistence and add nothing. The weekly season instead asks
"does 'same hour last week' beat 'h hours ago'?" — a genuinely distinct, brutally cheap
reference that the literature (DLinear, Zeng et al. AAAI'23) flags as a strong baseline
worth reporting. Beating it (not just persistence) makes the ST-GNN's edge harder to
dismiss.

No-leakage guarantee: for a target time T = origin t + horizon h, the referenced value
y(T - S) is known at the forecast origin t iff S >= h. We therefore require the season
to be >= the largest requested horizon and refuse otherwise (CLAUDE.md Section 11 — no
future information may enter a forecast).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalNaiveForecaster:
    name = "seasonal_naive"

    def __init__(self, season_h: int = 168):
        self.season_h = season_h

    def fit(self, train_df: pd.DataFrame) -> "SeasonalNaiveForecaster":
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
        """Prediction for test row j is the observed value `season_h` steps earlier.

        Aligned row-for-row to `test_df`. The shift is computed within each station so
        one station's history never leaks into another's forecast; the first `season_h`
        steps of each station borrow that station's train tail. Because the prediction is
        keyed to the target time (not the horizon), the same array is returned for every
        horizon — like the ARIMA baseline.
        """
        L = max(1, self.season_h // time_step_h)
        if horizons_h:
            max_steps = max(horizons_h) // time_step_h
            if L < max_steps:
                raise ValueError(
                    f"season_h={self.season_h} < max horizon {max(horizons_h)}h: the "
                    "referenced value would lie after the forecast origin (leakage). "
                    "Use a season >= the largest horizon."
                )

        has_station = "station_id" in test_df.columns
        n = len(test_df)
        target = test_df[target_col].to_numpy(dtype=float)

        if has_station:
            codes = test_df["station_id"].to_numpy()
            groups = [(k, np.where(codes == k)[0]) for k in pd.unique(codes)]
        else:
            groups = [(None, np.arange(n))]

        # per-station train tail of length L (chronological)
        if has_station and "station_id" in train_df.columns:
            tdf = train_df.sort_values("datetime") if "datetime" in train_df.columns else train_df
            tails = {
                k: g[target_col].to_numpy(dtype=float)[-L:]
                for k, g in tdf.groupby("station_id")
            }
        else:
            tv = train_df[target_col].to_numpy(dtype=float)
            tails = {None: tv[-L:]}

        base = np.empty(n, dtype=float)
        for key, pos in groups:
            vals = target[pos]                       # test target, chronological
            tail = tails.get(key, np.empty(0, dtype=float))
            if tail.shape[0] < L:                    # left-pad short tails with NaN
                tail = np.concatenate([np.full(L - tail.shape[0], np.nan), tail])
            combined = np.concatenate([tail, vals])  # [L + len(vals)]
            base[pos] = combined[: len(vals)]        # pred[j] = value L steps before vals[j]

        return {h: base.copy() for h in horizons_h}
