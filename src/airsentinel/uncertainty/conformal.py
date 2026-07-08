"""Split-conformal exceedance probability + prediction intervals for PM2.5 forecasts.

Turns a point forecast ŷ into (a) a calibrated probability that the true value crosses a
threshold — P(y > 250 µg/m³), the "Severe" alarm as a probability instead of a yes/no — and
(b) a distribution-free prediction interval with a coverage guarantee.

Method (split conformal, Vovk et al.; Angelopoulos & Bates 2023 tutorial):
  - On a held-out CALIBRATION set (not the test set, not the gradient-training targets), collect
    the model's signed residuals r = y - ŷ, per horizon.
  - Exceedance:  P(y > τ | ŷ) ≈ mean( ŷ + r > τ ) = mean( r > τ - ŷ ) over calibration residuals.
    This is the empirical CDF of residuals evaluated at (τ - ŷ) — a nonparametric, calibrated
    probability that needs no Gaussian assumption (PM2.5 residuals are heavy-tailed and skewed).
  - Interval: the (α/2, 1-α/2) empirical quantiles of r give a split-conformal (1-α) interval
    [ŷ + q_lo, ŷ + q_hi] with marginal coverage ≥ 1-α by exchangeability of calibration/test.

Honest caveat (documented at the calibration site): our calibration set is the tail of the
TRAINING period (the model's early-stopping validation region), which is near- but not fully
out-of-sample — so intervals may be mildly optimistic. Stated plainly rather than hidden.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ConformalCalibrator:
    """Holds per-horizon calibration residuals; emits exceedance probs + intervals."""

    def __init__(self, residuals_by_h: dict[int, list[float]], calib_note: str = ""):
        # store sorted residual arrays per horizon for fast empirical-CDF / quantile lookups
        self.residuals: dict[int, np.ndarray] = {
            int(h): np.sort(np.asarray(r, dtype=float)) for h, r in residuals_by_h.items()
        }
        self.calib_note = calib_note

    # ---- persistence -------------------------------------------------------- #
    def to_json(self, path: str | Path) -> None:
        payload = {
            "calib_note": self.calib_note,
            "residuals_by_h": {str(h): r.tolist() for h, r in self.residuals.items()},
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "ConformalCalibrator":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["residuals_by_h"], d.get("calib_note", ""))

    # ---- inference ---------------------------------------------------------- #
    def exceedance_prob(self, yhat: float, horizon_h: int, threshold: float = 250.0) -> float:
        """P(true value > threshold | forecast ŷ), from the empirical residual CDF."""
        r = self.residuals.get(int(horizon_h))
        if r is None or r.size == 0 or yhat is None or np.isnan(yhat):
            return float("nan")
        # P(r > threshold - yhat) = fraction of residuals above the needed jump
        need = threshold - yhat
        # searchsorted on the sorted residuals: count strictly greater
        idx = np.searchsorted(r, need, side="right")
        return float((r.size - idx) / r.size)

    def interval(self, yhat: float, horizon_h: int, alpha: float = 0.1) -> tuple[float, float]:
        """(1-alpha) split-conformal prediction interval [lo, hi] around ŷ."""
        r = self.residuals.get(int(horizon_h))
        if r is None or r.size == 0 or yhat is None or np.isnan(yhat):
            return (float("nan"), float("nan"))
        q_lo = float(np.quantile(r, alpha / 2.0))
        q_hi = float(np.quantile(r, 1.0 - alpha / 2.0))
        return (max(0.0, yhat + q_lo), yhat + q_hi)  # PM2.5 can't be negative
