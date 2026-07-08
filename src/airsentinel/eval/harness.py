"""Evaluation harness — the spine of the whole project.

Enforces the two rules that keep the benchmark honest (CLAUDE.md Section 11):
  1. TEMPORAL split only. `temporal_split` refuses to shuffle. A random split leaks
     future info into training and produces an indefensible number.
  2. Every forecaster (persistence, ARIMA, ST-GNN) is scored through the SAME path,
     so the comparison is apples-to-apples.

A "forecaster" here is any object with:
    predict(history_df, horizons_h) -> dict[horizon -> np.ndarray of predictions]
aligned to the test index. See airsentinel.baselines for the reference shape.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .metrics import horizon_scores, pct_improvement


class Forecaster(Protocol):
    name: str

    def fit(self, train_df: pd.DataFrame) -> "Forecaster": ...

    def predict(
        self, history_df: pd.DataFrame, test_df: pd.DataFrame, horizons_h: list[int]
    ) -> dict[int, np.ndarray]: ...


def temporal_split(
    df: pd.DataFrame, split_date: str, time_col: str = "datetime"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split strictly in time. Everything before `split_date` -> train; on/after -> test.

    Refuses to operate without a real datetime axis. This function is intentionally the
    ONLY supported way to split data in this repo — do not add a random-split helper.
    """
    if time_col not in df.columns:
        raise KeyError(
            f"temporal_split needs a '{time_col}' column. Random splits are forbidden "
            "for autocorrelated air-quality data (CLAUDE.md Section 11)."
        )
    ts = pd.to_datetime(df[time_col])
    cut = pd.to_datetime(split_date)
    train = df.loc[ts < cut].copy()
    test = df.loc[ts >= cut].copy()
    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            f"split_date={split_date} produced an empty side "
            f"(train={len(train)}, test={len(test)}). Pick a date inside the data range."
        )
    return train, test


def shared_support_mask(
    y: np.ndarray, preds: dict[str, np.ndarray]
) -> np.ndarray:
    """One shared valid-row mask: True where y_true AND every forecaster are non-NaN.

    The honest fix for audit defect C2: scoring each forecaster on its own {non-NaN}
    support set compares them on DIFFERENT rows (the ST-GNN emits a value for every row,
    the lag-based baselines emit NaN where their source is missing). To make the
    %-improvement a true like-for-like ratio, all forecasters must be scored on the
    intersection of their supports. This mirrors the pattern already used correctly in
    `scripts/early_warning.py`. Used by `scripts/rescore.py`.

    Args:
        y:     ground-truth array (may contain NaN).
        preds: {forecaster_name: prediction array}, all aligned to `y` and same length.
    Returns:
        boolean mask over the rows; True == usable by ALL forecasters.
    """
    yt = np.asarray(y, dtype=float).ravel()
    mask = ~np.isnan(yt)
    for name, p in preds.items():
        pa = np.asarray(p, dtype=float).ravel()
        if pa.shape != yt.shape:
            raise ValueError(
                f"shared_support_mask: '{name}' shape {pa.shape} != y shape {yt.shape}"
            )
        mask &= ~np.isnan(pa)
    return mask


@dataclass
class ForecastResult:
    name: str
    scores: dict[int, dict[str, float]]  # {horizon: {"rmse":..,"mae":..}}


def evaluate_forecaster(
    model: Forecaster,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizons_h: list[int],
    target_col: str = "pm25",
) -> ForecastResult:
    """Fit on train, predict on test, score per horizon."""
    model.fit(train_df)
    preds = model.predict(train_df, test_df, horizons_h)

    y_true: dict[int, np.ndarray] = {}
    for h in horizons_h:
        # ground truth for horizon h is the target shifted h steps ahead within test.
        # Forecasters return predictions aligned to this same convention.
        y_true[h] = test_df[target_col].to_numpy()
    scores = horizon_scores(y_true, preds)
    return ForecastResult(name=model.name, scores=scores)


def benchmark_table(
    results: list[ForecastResult],
    baseline_name: str = "persistence",
    metric: str = "rmse",
) -> pd.DataFrame:
    """Build the centerpiece comparison table: models x horizons, with %-improvement
    over the baseline. This DataFrame is what gets written to outputs/benchmarks/.
    """
    horizons = sorted(next(iter(results)).scores.keys())
    baseline = next((r for r in results if r.name == baseline_name), None)

    rows = []
    for r in results:
        row: dict[str, object] = {"model": r.name}
        for h in horizons:
            row[f"{metric}_{h}h"] = round(r.scores[h][metric], 3)
            if baseline is not None and r.name != baseline_name:
                imp = pct_improvement(baseline.scores[h][metric], r.scores[h][metric])
                row[f"impr_vs_{baseline_name}_{h}h_%"] = round(imp, 1)
        rows.append(row)
    return pd.DataFrame(rows)
