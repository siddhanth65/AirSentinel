"""Forecast metrics. Computed identically for every model so the benchmark is fair.

These are the numbers that win Technical Excellence (CLAUDE.md Section 7). The only
percentage that may ever appear in the deck/video is `pct_improvement` computed here on
our own Delhi data (Hard Constraint #1).
"""
from __future__ import annotations

import numpy as np


def _align(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten and drop positions where either side is NaN (missing observations)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    mask = ~(np.isnan(yt) | np.isnan(yp))
    if not mask.any():
        raise ValueError("no overlapping non-NaN values to score")
    return yt[mask], yp[mask]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _align(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def episode_rmse(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 250.0
) -> float:
    """RMSE restricted to high-pollution episode hours (y_true > threshold µg/m³).

    Delhi's decision-relevant failures are the severe-AQI peaks (PM2.5 > 250 is the
    'Severe' band of India's national AQI), where naive persistence misses worst.
    Reported alongside overall RMSE so the benchmark reflects the hours that matter
    for enforcement, not just the easy calm days (CLAUDE.md Section 7).

    Returns NaN if no observation in the window exceeds the threshold.
    """
    yt, yp = _align(y_true, y_pred)
    mask = yt > threshold
    if not mask.any():
        return float("nan")
    e = yt[mask] - yp[mask]
    return float(np.sqrt(np.mean(e ** 2)))


def pct_improvement(baseline_error: float, model_error: float) -> float:
    """% reduction in error vs a baseline. Positive = model is better.

    This is the headline number (Section 7). Reported against persistence.
    """
    if baseline_error == 0:
        return float("nan")
    return float((baseline_error - model_error) / baseline_error * 100.0)


def horizon_scores(
    y_true: dict[int, np.ndarray],
    y_pred: dict[int, np.ndarray],
) -> dict[int, dict[str, float]]:
    """RMSE + MAE per forecast horizon.

    Args:
        y_true / y_pred: {horizon_hours: array of values for that horizon}.
    Returns:
        {horizon: {"rmse": ..., "mae": ...}}
    """
    out: dict[int, dict[str, float]] = {}
    for h in sorted(y_true):
        out[h] = {"rmse": rmse(y_true[h], y_pred[h]), "mae": mae(y_true[h], y_pred[h])}
    return out
