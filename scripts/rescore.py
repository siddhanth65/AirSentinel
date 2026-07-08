"""Canonical re-scoring — ONE source of truth for every reported number (audit fixes C2 + C4).

Loads the canonical ST-GNN checkpoint (no retraining) and the SAME feature frame training
used, temporal-splits, and computes predictions for ALL five forecasters on the full test
window:  persistence, seasonal_naive, dlinear, arima (now horizon-resolved), stgnn.

Then it builds ONE shared support mask PER HORIZON — rows where y_true AND every forecaster
is non-NaN — and scores all of them on that identical mask (fixing C2: previously each model
was scored on its own {non-NaN} rows, an apples-to-oranges comparison). Every downstream doc
number (benchmark_table, regime_breakdown) is regenerated here from one checkpoint, so no two
artifacts can silently disagree (fixing C4).

Outputs (all regenerated together):
  outputs/benchmarks/benchmark_table.csv / .md     (all models, shared-mask RMSE/MAE + impr)
  outputs/benchmarks/regime_breakdown.md           (overall + winter + COVID, + episode >250)

Run AFTER scripts/train.py (which writes the checkpoint). CPU only.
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

from airsentinel.config import load_config
from airsentinel.data.pipeline import load_feature_frame
from airsentinel.eval.harness import temporal_split, shared_support_mask
from airsentinel.eval.metrics import rmse, mae, episode_rmse, pct_improvement
from airsentinel.baselines import (
    PersistenceForecaster,
    SeasonalNaiveForecaster,
    DLinearForecaster,
    ARIMAForecaster,
)
from airsentinel.models.stgnn import STGNNForecaster

CKPT = REPO_ROOT / "outputs" / "checkpoints" / "stgnn_best.pt"
BENCH_CSV = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.csv"
BENCH_MD = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.md"
REGIME_MD = REPO_ROOT / "outputs" / "benchmarks" / "regime_breakdown.md"

EPISODE_THRESHOLD = 250.0  # India AQI 'Severe' band; the enforcement-relevant hours
COVID_CUT = "2020-03-01"   # winter (project focus) is everything before this; COVID is on/after

# fixed print / table order
MODEL_ORDER = ["persistence", "arima", "seasonal_naive", "dlinear", "stgnn"]


def main() -> None:
    cfg = load_config()
    horizons: list[int] = cfg["forecast"]["horizons_h"]
    season_h = cfg.get("baselines", {}).get("seasonal_naive_h", 168)
    arima_order = tuple(cfg.get("baselines", {}).get("arima_order", (2, 0, 2)))
    win = cfg.get("model", {}).get("input_window_h", 72)

    df, _coord = load_feature_frame(cfg, REPO_ROOT)
    train_df, test_df = temporal_split(df, cfg["split"]["split_date"])
    print(f"[rescore] train={len(train_df):,} rows  test={len(test_df):,} rows")

    model = STGNNForecaster.load_checkpoint(CKPT, device="cpu")

    print("[rescore] predicting all five forecasters on the full test window...")
    preds: dict[str, dict[int, np.ndarray]] = {
        "persistence": PersistenceForecaster().fit(train_df).predict(train_df, test_df, horizons),
        "seasonal_naive": SeasonalNaiveForecaster(season_h=season_h).fit(train_df).predict(train_df, test_df, horizons),
        "dlinear": DLinearForecaster(input_window=win).fit(train_df).predict(train_df, test_df, horizons),
        "arima": ARIMAForecaster(order=arima_order).fit(train_df).predict(train_df, test_df, horizons),
        "stgnn": model.predict(train_df, test_df, horizons),
    }

    y = test_df["pm25"].to_numpy(dtype=float)
    dt = pd.to_datetime(test_df["datetime"]).to_numpy()
    covid = dt >= np.datetime64(COVID_CUT)

    # ONE shared mask per horizon: y_true AND every forecaster non-NaN (audit C2).
    shared: dict[int, np.ndarray] = {
        h: shared_support_mask(y, {name: preds[name][h] for name in MODEL_ORDER})
        for h in horizons
    }
    for h in horizons:
        print(f"[rescore] h={h}h shared-support rows: {int(shared[h].sum()):,} "
              f"({shared[h].mean()*100:.1f}% of {len(y):,})")

    # ------------------------------------------------------------------ #
    # 1) Benchmark table (shared-mask RMSE/MAE + impr vs persistence)      #
    # ------------------------------------------------------------------ #
    rows = []
    for name in MODEL_ORDER:
        row: dict[str, object] = {"model": name}
        for h in horizons:
            m = shared[h]
            r = rmse(y[m], preds[name][h][m])
            a = mae(y[m], preds[name][h][m])
            row[f"rmse_{h}h"] = round(r, 3)
            row[f"mae_{h}h"] = round(a, 3)
            if name != "persistence":
                pr = rmse(y[m], preds["persistence"][h][m])
                row[f"impr_vs_persistence_{h}h_%"] = round(pct_improvement(pr, r), 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    BENCH_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(BENCH_CSV, index=False)

    # markdown: RMSE + impr (the centerpiece), MAE lives in the CSV.
    md_cols = ["model"] + [f"rmse_{h}h" for h in horizons] + \
              [f"impr_vs_persistence_{h}h_%" for h in horizons]
    md_tbl = table[md_cols]
    meteo_on = cfg.get("model", {}).get("use_meteo_features", True)
    sat_on = cfg.get("model", {}).get("use_satellite_features", False)
    md_lines = [
        "# AirSentinel -- Forecast Scoreboard (full test window)\n",
        f"Data: CPCB Delhi 2015-2020 ({cfg['project']['city']}), temporal split at "
        f"{cfg['split']['split_date']} (ERA5 meteo fusion: {'on' if meteo_on else 'off'}; "
        f"VIIRS fire: {'on' if sat_on else 'off'}).",
        "Improvement = RMSE reduction vs persistence. **All models scored on ONE shared "
        "support mask per horizon** (rows where the target AND every forecaster is non-NaN), "
        "so the %-improvement is a true like-for-like ratio (audit fix C2). "
        "**ARIMA is now horizon-resolved h-step** (fixed train params, Kalman re-anchored at "
        "every origin), not the earlier open-loop mean forecast (audit fix C3). MAE per "
        "horizon is in `benchmark_table.csv`. Regenerated by `scripts/rescore.py` from the "
        "single canonical checkpoint (see `regime_breakdown.md` for winter / COVID slices).\n",
        md_tbl.to_markdown(index=False), "\n",
    ]
    BENCH_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[rescore] wrote {BENCH_CSV}")
    print(f"[rescore] wrote {BENCH_MD}")
    print(md_tbl.to_string(index=False))

    # ------------------------------------------------------------------ #
    # 2) Regime breakdown (overall + winter + COVID; episode >250)         #
    #    same shared masks, sliced by regime window.                       #
    # ------------------------------------------------------------------ #
    windows = {
        "A. FULL TEST": np.ones(len(y), dtype=bool),
        "B. WINTER ONLY": ~covid,             # Oct 2019 - Feb 2020 (project focus)
        "C. COVID LOCKDOWN": covid,           # Mar 2020 - Jul 2020 (out-of-distribution)
    }

    overall_rows: list[dict] = []
    episode_rows: list[dict] = []
    for label, wmask in windows.items():
        for h in horizons:
            m = shared[h] & wmask
            if m.sum() == 0:
                continue
            ym = y[m]
            pr = rmse(ym, preds["persistence"][h][m])
            sr = rmse(ym, preds["seasonal_naive"][h][m])
            dr = rmse(ym, preds["dlinear"][h][m])
            gr = rmse(ym, preds["stgnn"][h][m])
            overall_rows.append({
                "window": label, "horizon": h,
                "persist": pr, "snaive": sr, "dlinear": dr, "stgnn": gr,
                "impr": pct_improvement(pr, gr),
            })
            # episodes: observed >250 within the shared+window mask
            pe = episode_rmse(ym, preds["persistence"][h][m], EPISODE_THRESHOLD)
            de = episode_rmse(ym, preds["dlinear"][h][m], EPISODE_THRESHOLD)
            ge = episode_rmse(ym, preds["stgnn"][h][m], EPISODE_THRESHOLD)
            n_ep = int(np.sum(ym > EPISODE_THRESHOLD))
            episode_rows.append({
                "window": label, "horizon": h,
                "persist": pe, "dlinear": de, "stgnn": ge,
                "dimpr": pct_improvement(pe, de), "gimpr": pct_improvement(pe, ge),
                "n_ep": n_ep,
            })

    lines = [
        "# Regime Breakdown -- ST-GNN vs baselines by test window\n",
        "Generated by `scripts/rescore.py` from the saved checkpoint (no retraining). "
        "Forecasts are computed once on the full contiguous test window, then sliced by "
        "regime so each slice keeps proper lead-in history. **All forecasters are scored on "
        "one shared support mask per horizon** (target AND every forecaster non-NaN; audit "
        "fix C2). Improvement = RMSE reduction vs persistence (the hardest honest short-"
        "horizon baseline).\n",
        "## Overall RMSE (PM2.5, ug/m3)\n",
        "| window | horizon | persistence | seasonal-naive | dlinear | stgnn | impr vs persist |",
        "|:-------|:--------|------------:|---------------:|--------:|------:|----------------:|",
    ]
    for r in overall_rows:
        lines.append(
            f"| {r['window']} | {r['horizon']}h | {r['persist']:.2f} | {r['snaive']:.2f} | "
            f"{r['dlinear']:.2f} | {r['stgnn']:.2f} | {r['impr']:+.1f}% |"
        )
    lines += [
        "\n## High-pollution episodes only (hours with observed PM2.5 > 250 ug/m3)\n",
        "The enforcement-relevant hours -- where naive persistence misses worst. DLinear "
        "(overall-RMSE-optimal linear) smooths the peaks and loses; the tail-weighted ST-GNN "
        "is tuned to win exactly here.\n",
        "| window | horizon | persistence | dlinear (impr) | stgnn (impr) | episode hrs |",
        "|:-------|:--------|------------:|:---------------|:-------------|------------:|",
    ]
    for r in episode_rows:
        def _fmt(v):  # noqa: E306
            return "n/a" if (v is None or np.isnan(v)) else f"{v:.2f}"
        de = "n/a" if np.isnan(r["dlinear"]) else f"{r['dlinear']:.2f} ({r['dimpr']:+.1f}%)"
        ge = "n/a" if np.isnan(r["stgnn"]) else f"{r['stgnn']:.2f} ({r['gimpr']:+.1f}%)"
        lines.append(
            f"| {r['window']} | {r['horizon']}h | {_fmt(r['persist'])} | {de} | {ge} "
            f"| {r['n_ep']:,} |"
        )
    REGIME_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[rescore] wrote {REGIME_MD}")


if __name__ == "__main__":
    main()
