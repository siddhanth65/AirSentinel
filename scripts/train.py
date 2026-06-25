"""Week 2: train the ST-GNN and add it to the benchmark scoreboard.

Usage:
    python scripts/train.py            # train ST-GNN, re-score vs locked baselines

Refuses to run if the baseline table does not already exist — the ST-GNN's only
job is to beat the locked baselines (CLAUDE.md Hard Constraint #2).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd

from airsentinel.config import load_config
from airsentinel.data.cpcb_kaggle import load_cpcb_kaggle
from airsentinel.data.clean import clean_measurements
from airsentinel.data.delhi_coords import DELHI_STATION_COORDS
from airsentinel.eval.harness import (
    ForecastResult,
    benchmark_table,
    evaluate_forecaster,
    temporal_split,
)
from airsentinel.graph.build_graph import build_station_graph
from airsentinel.models.stgnn import STGNNForecaster

BENCHMARK_CSV  = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.csv"
BENCHMARK_MD   = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.md"
CHECKPOINT_DIR = REPO_ROOT / "outputs" / "checkpoints"
CHECKPOINT_PT  = CHECKPOINT_DIR / "stgnn_best.pt"


def resolve_path(cfg: dict, rel: str) -> Path:
    return REPO_ROOT / rel


def main() -> None:
    if not BENCHMARK_CSV.exists():
        raise SystemExit(
            "Baseline scoreboard not found. Run `python scripts/run_baselines.py` first — "
            "the ST-GNN must beat a LOCKED baseline (CLAUDE.md Hard Constraint #2)."
        )

    cfg = load_config()
    horizons: list[int] = cfg["forecast"]["horizons_h"]

    # --- Load data (same source as run_baselines.py) ---
    source = cfg["data"].get("source", "openaq")
    if source == "cpcb_kaggle":
        raw = load_cpcb_kaggle(
            raw_dir=resolve_path(cfg, f"{cfg['data']['raw_dir']}/cpcb_kaggle"),
            city=cfg["project"]["city"],
        )
    else:
        raise NotImplementedError(
            f"source={source!r} not yet wired in train.py — use source=cpcb_kaggle"
        )

    # Attach known coordinates to Kaggle stations (no lat/lon in Kaggle mirror)
    coord_df = pd.DataFrame(
        [{"station_id": k, "lat": v[0], "lon": v[1]}
         for k, v in DELHI_STATION_COORDS.items()]
    )
    raw = raw.drop(columns=["lat", "lon"], errors="ignore").merge(coord_df, on="station_id", how="left")

    df = clean_measurements(
        raw,
        target_col=cfg["forecast"]["target"],
        invalid_values=cfg["data"]["invalid_values"],
        max_gap_interp_h=cfg["data"]["max_gap_interp_h"],
    )

    # --- Attach ERA5 meteorology (exogenous physical drivers; CLAUDE.md Layer 1) ---
    if cfg.get("model", {}).get("use_meteo_features", True):
        from airsentinel.data.meteo import load_meteo, attach_meteo
        meteo = load_meteo(
            coord_df,
            start_date=str(cfg["data"]["history_start"])[:10],
            end_date=str(cfg["data"]["history_end"])[:10],
            cache_dir=resolve_path(cfg, f"{cfg['data']['raw_dir']}/meteo"),
        )
        df = attach_meteo(df, meteo)
    else:
        print("[train] use_meteo_features=false -> station-only ablation (no meteo)")

    train_df, test_df = temporal_split(df, cfg["split"]["split_date"])
    print(f"[train] train={len(train_df):,} rows  test={len(test_df):,} rows")

    # --- Build station graph ---
    stations_with_coords = (
        train_df[["station_id", "lat", "lon"]]
        .dropna()
        .drop_duplicates("station_id")
    )
    graph = build_station_graph(stations_with_coords, k=cfg["graph"]["k_neighbors"])
    print(f"[train] graph: {len(graph['node_ids'])} nodes, {graph['edge_index'].shape[1]} edges")

    # --- Train ST-GNN ---
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    model = STGNNForecaster(graph=graph, cfg=cfg.get("model", {}))
    result: ForecastResult = evaluate_forecaster(model, train_df, test_df, horizons)

    # Save checkpoint so inference doesn't need retraining
    import torch, pickle
    ckpt = {
        "model_state": model._model.state_dict(),
        "station_ids": model._station_ids,
        "mean": model._mean,
        "std": model._std,
        "graph": graph,
        "horizons_h": model.horizons_h,
        "cfg": cfg.get("model", {}),
    }
    torch.save(ckpt, CHECKPOINT_PT)
    print(f"[train] checkpoint saved -> {CHECKPOINT_PT}")

    print("\n=== ST-GNN SCORES ===")
    for h in horizons:
        s = result.scores[h]
        print(f"  h={h:2d}h  RMSE={s['rmse']:.3f}  MAE={s['mae']:.3f}")

    # --- Merge with existing baseline table and re-write ---
    existing = pd.read_csv(BENCHMARK_CSV)
    # remove any prior stgnn row so we can replace with fresh numbers
    existing = existing[existing["model"] != "stgnn"].copy()

    # rebuild full results list from existing table
    from airsentinel.eval.harness import ForecastResult
    from airsentinel.eval.metrics import horizon_scores

    # reconstruct persistence result from existing CSV for pct_improvement
    existing_results = []
    for _, row in existing.iterrows():
        scores: dict[int, dict[str, float]] = {}
        for h in horizons:
            rmse_col = f"rmse_{h}h"
            mae_col  = f"mae_{h}h"
            if rmse_col in row:
                scores[h] = {
                    "rmse": float(row[rmse_col]),
                    "mae":  float(row.get(mae_col, float("nan"))),
                }
        existing_results.append(ForecastResult(name=str(row["model"]), scores=scores))

    all_results = existing_results + [result]
    tbl = benchmark_table(all_results, baseline_name="persistence")

    # Write outputs
    BENCHMARK_CSV.parent.mkdir(parents=True, exist_ok=True)
    tbl.to_csv(BENCHMARK_CSV, index=False)

    meteo_on = cfg.get("model", {}).get("use_meteo_features", True)
    md_lines = ["# AirSentinel -- Forecast Scoreboard (full test window)\n",
                f"Data: CPCB Delhi 2015-2020 ({cfg['project']['city']}), "
                f"temporal split at {cfg['split']['split_date']} "
                f"(ERA5 meteo fusion: {'on' if meteo_on else 'off'}).",
                "Improvement = RMSE reduction vs persistence. See "
                "`regime_breakdown.md` (winter / COVID) and `meteo_ablation.md`.\n",
                tbl.to_markdown(index=False), "\n"]
    BENCHMARK_MD.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\n=== UPDATED SCOREBOARD ===")
    print(tbl.to_string(index=False))
    print(f"\n[train] wrote {BENCHMARK_CSV}")
    print(f"[train] wrote {BENCHMARK_MD}")


if __name__ == "__main__":
    main()
