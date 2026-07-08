"""Diagnostic: slice the test set by regime to expose the COVID confounder.

SUPERSEDED for canonical numbers by `scripts/rescore.py`, which scores every forecaster on
ONE shared support mask (audit fix C2) and regenerates benchmark_table + regime_breakdown
from the single canonical checkpoint. This script still runs and is a useful quick regime
probe, but it scores persistence/seasonal-naive/stgnn on their own per-forecaster support
(the C2 defect), so its exact figures can differ slightly from rescore's. Prefer rescore.py
for any number that goes in the README/document.

Loads the saved ST-GNN checkpoint (no retraining) and scores BOTH the model and
persistence on:
  (A) full test window         Oct 2019 - Jul 2020
  (B) winter season only       Oct 2019 - Feb 2020   (the project's stated focus window)
  (C) COVID lockdown only      Mar 2020 - Jul 2020   (out-of-distribution, never in train)

If the model beats persistence cleanly on (B) but not (A), the COVID period is the
confounder -- a measured fact, not an excuse.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from airsentinel.config import load_config
from airsentinel.data.cpcb_kaggle import load_cpcb_kaggle
from airsentinel.data.clean import clean_measurements
from airsentinel.data.delhi_coords import DELHI_STATION_COORDS
from airsentinel.eval.harness import temporal_split
from airsentinel.eval.metrics import rmse, mae, episode_rmse, pct_improvement
from airsentinel.baselines import PersistenceForecaster, SeasonalNaiveForecaster
from airsentinel.models.stgnn import STGNNForecaster

EPISODE_THRESHOLD = 250.0  # PM2.5 ug/m3 -- India AQI 'Severe' band; the enforcement-relevant hours

CKPT = REPO_ROOT / "outputs" / "checkpoints" / "stgnn_best.pt"


def load_model() -> STGNNForecaster:
    # CPU inference (see STGNNForecaster.load_checkpoint): trivial for 38 stations, never
    # fights a training run for the 4GB GPU, reproducible without any GPU.
    return STGNNForecaster.load_checkpoint(CKPT, device="cpu")


def score_mask(
    label: str,
    y: np.ndarray,
    preds: dict[str, dict[int, np.ndarray]],
    mask: np.ndarray,
    horizons: list[int],
    rows_out: list[dict],
    threshold: float = EPISODE_THRESHOLD,
) -> None:
    """Score every forecaster on the rows selected by `mask`.

    Predictions are computed ONCE on the full contiguous test window (see main) and
    sliced here, so each regime keeps its proper lead-in history. Reports overall RMSE
    plus episode RMSE (only the hours with observed PM2.5 > threshold).
    """
    if mask.sum() == 0:
        print(f"\n[{label}] empty window, skipping")
        return
    ym = y[mask]
    n_ep = int(np.sum(ym > threshold))
    print(f"\n=== {label} ===  ({int(mask.sum()):,} rows, pm25 mean={np.nanmean(ym):.1f}, "
          f"episode hrs>{threshold:.0f}={n_ep:,})")
    print(f"{'horizon':>7} | {'persist':>8} | {'snaive':>8} | {'stgnn':>8} | {'impr%':>6} "
          f"| {'pers>250':>9} | {'gnn>250':>9} | {'ep impr%':>8}")
    for h in horizons:
        pr = rmse(ym, preds["persistence"][h][mask])
        sr = rmse(ym, preds["seasonal_naive"][h][mask])
        gr = rmse(ym, preds["stgnn"][h][mask])
        imp = pct_improvement(pr, gr)
        pe = episode_rmse(ym, preds["persistence"][h][mask], threshold)
        ge = episode_rmse(ym, preds["stgnn"][h][mask], threshold)
        eimp = pct_improvement(pe, ge)
        print(f"{h:>5}h  | {pr:>8.2f} | {sr:>8.2f} | {gr:>8.2f} | {imp:>5.1f}% "
              f"| {pe:>9.2f} | {ge:>9.2f} | {eimp:>7.1f}%")
        rows_out.append({
            "window": label.split("(")[0].strip(),
            "horizon": h,
            "persist_rmse": round(pr, 2),
            "snaive_rmse": round(sr, 2),
            "stgnn_rmse": round(gr, 2),
            "impr_%": round(imp, 1),
            "persist_ep_rmse": None if np.isnan(pe) else round(pe, 2),
            "stgnn_ep_rmse": None if np.isnan(ge) else round(ge, 2),
            "ep_impr_%": None if np.isnan(eimp) else round(eimp, 1),
            "n_episode_hrs": n_ep,
        })


def main() -> None:
    cfg = load_config()
    horizons = cfg["forecast"]["horizons_h"]

    # shared loader -> same feature set as training (meteo + optional fire per config flags)
    from airsentinel.data.pipeline import load_feature_frame
    df, coord_df = load_feature_frame(cfg, REPO_ROOT)

    train_df, test_full = temporal_split(df, cfg["split"]["split_date"])
    model = load_model()

    # Predict ONCE on the full contiguous test window, then slice by regime. More correct
    # than re-predicting per subset: every forecaster gets its proper lead-in history
    # across the train->test boundary, and the COVID slice's early rows reference late-Feb
    # winter values rather than the September train tail.
    season_h = cfg.get("baselines", {}).get("seasonal_naive_h", 168)
    preds: dict[str, dict[int, np.ndarray]] = {
        "persistence": PersistenceForecaster().fit(train_df).predict(train_df, test_full, horizons),
        "seasonal_naive": SeasonalNaiveForecaster(season_h=season_h).fit(train_df).predict(train_df, test_full, horizons),
        "stgnn": model.predict(train_df, test_full, horizons),
    }
    y = test_full["pm25"].to_numpy()
    dt = pd.to_datetime(test_full["datetime"]).to_numpy()
    cut = np.datetime64("2020-03-01")
    masks = {
        "A. FULL TEST  (Oct 2019 - Jul 2020)": np.ones(len(y), dtype=bool),
        "B. WINTER ONLY (Oct 2019 - Feb 2020)  [project focus]": dt < cut,
        "C. COVID LOCKDOWN (Mar - Jul 2020)  [out-of-distribution]": dt >= cut,
    }

    rows: list[dict] = []
    for label, mask in masks.items():
        score_mask(label, y, preds, mask, horizons, rows)

    # Regime breakdown for a quick probe. The CANONICAL regime_breakdown.md is owned by
    # scripts/rescore.py (shared-mask scoring, audit fix C2); we write a distinct file here
    # so this diagnostic can never clobber the canonical numbers.
    out_md = REPO_ROOT / "outputs" / "benchmarks" / "regime_breakdown_diagnose.md"
    lines = [
        "# Regime Breakdown (diagnostic, per-forecaster support) -- ST-GNN vs baselines\n",
        "SUPERSEDED by `outputs/benchmarks/regime_breakdown.md` (from `scripts/rescore.py`, "
        "shared-mask scoring). Generated by `scripts/diagnose.py` from the saved checkpoint "
        "(no retraining). Scores each forecaster on its own non-NaN support (audit defect C2), "
        "so figures can differ slightly from the canonical shared-mask table. "
        "Forecasts are computed once on the full contiguous test window, then sliced by "
        "regime so each slice keeps proper lead-in history. Improvement = RMSE reduction "
        "vs persistence (the hardest honest short-horizon baseline).\n",
        "## Overall RMSE (PM2.5, ug/m3)\n",
        "| window | horizon | persistence | seasonal-naive | stgnn | impr vs persist |",
        "|:-------|:--------|------------:|---------------:|------:|----------------:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['window']} | {r['horizon']}h | {r['persist_rmse']:.2f} | "
            f"{r['snaive_rmse']:.2f} | {r['stgnn_rmse']:.2f} | {r['impr_%']:+.1f}% |"
        )
    lines += [
        "\n## High-pollution episodes only (hours with observed PM2.5 > 250 ug/m3)\n",
        "The enforcement-relevant hours -- where naive persistence misses worst.\n",
        "| window | horizon | persistence | stgnn | impr | episode hrs |",
        "|:-------|:--------|------------:|------:|-----:|------------:|",
    ]
    for r in rows:
        pe = "n/a" if r["persist_ep_rmse"] is None else f"{r['persist_ep_rmse']:.2f}"
        ge = "n/a" if r["stgnn_ep_rmse"] is None else f"{r['stgnn_ep_rmse']:.2f}"
        ei = "n/a" if r["ep_impr_%"] is None else f"{r['ep_impr_%']:+.1f}%"
        lines.append(
            f"| {r['window']} | {r['horizon']}h | {pe} | {ge} | {ei} | {r['n_episode_hrs']:,} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[diagnose] wrote {out_md}")


if __name__ == "__main__":
    main()
