"""Single feature-frame loader shared by train / diagnose / build_layer2.

Previously each script re-implemented: load CPCB mirror -> attach coords -> clean ->
attach ERA5 meteo -> (now) attach VIIRS fire. Centralised here so the feature set is
identical everywhere and the satellite wiring lives in one place.

Returns (df, coord_df). Which feature groups are attached is driven by config flags:
  model.use_meteo_features      -> ERA5 meteo columns (data/meteo.py)
  model.use_satellite_features  -> regional VIIRS fire column `fire` (data/satellite.py)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cpcb_kaggle import load_cpcb_kaggle
from .clean import clean_measurements
from .delhi_coords import DELHI_STATION_COORDS


def load_feature_frame(cfg: dict, repo_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    repo_root = Path(repo_root)
    raw_dir = repo_root / cfg["data"]["raw_dir"]

    source = cfg["data"].get("source", "cpcb_kaggle")
    if source != "cpcb_kaggle":
        raise NotImplementedError(f"source={source!r} not wired — use source=cpcb_kaggle")
    raw = load_cpcb_kaggle(raw_dir=raw_dir / "cpcb_kaggle", city=cfg["project"]["city"])

    coord_df = pd.DataFrame(
        [{"station_id": k, "lat": v[0], "lon": v[1]} for k, v in DELHI_STATION_COORDS.items()]
    )
    raw = raw.drop(columns=["lat", "lon"], errors="ignore").merge(coord_df, on="station_id", how="left")

    df = clean_measurements(
        raw,
        target_col=cfg["forecast"]["target"],
        invalid_values=cfg["data"]["invalid_values"],
        max_gap_interp_h=cfg["data"]["max_gap_interp_h"],
    )

    start = str(cfg["data"]["history_start"])[:10]
    end = str(cfg["data"]["history_end"])[:10]
    model_cfg = cfg.get("model", {})

    if model_cfg.get("use_meteo_features", True):
        from .meteo import load_meteo, attach_meteo
        meteo = load_meteo(coord_df, start_date=start, end_date=end, cache_dir=raw_dir / "meteo")
        df = attach_meteo(df, meteo)
    else:
        print("[pipeline] use_meteo_features=false -> station-only (no meteo)")

    if model_cfg.get("use_satellite_features", False):
        from .satellite import fetch_viirs_fire, attach_fire
        fire = fetch_viirs_fire(
            region_bbox=cfg["geo"]["fire_region_bbox"],
            start=start, end=end, cache_dir=raw_dir / "firms",
        )
        df = attach_fire(df, fire)
    else:
        print("[pipeline] use_satellite_features=false -> no fire feature (attribution deferred)")

    return df, coord_df
