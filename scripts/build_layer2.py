"""Week 3 — emit the Layer 2 JSON (the Layer 2 -> Layer 3 contract) from the checkpoint.

Loads the trained ST-GNN (CPU, no retraining), forecasts every station for a chosen
"issue time" T_issue, IDW-interpolates each horizon onto a ~1km grid over Delhi, and writes
a structured JSON of per-cell forecasts + CPCB AQI category.

Semantics (matches the eval harness): the model's prediction for a row is indexed by its
*target* time. So a snapshot issued at T_issue takes its h-hour forecast from the rows whose
datetime == T_issue + h. `generated_for_datetime` is T_issue (the replay "now").

Attribution is left NULL on purpose — no source signals (VIIRS fire / TROPOMI NO2) are wired
into the model yet, and fabricating a meteorology/biomass/traffic split would violate Hard
Constraint #3. A null here is honest; an invented split would not be.

    python scripts/build_layer2.py                 # auto-pick a severe winter issue time
    python scripts/build_layer2.py --datetime "2019-11-03 09:00"
    python scripts/build_layer2.py --resolution-km 2
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd

from airsentinel.config import load_config
from airsentinel.data.cpcb_kaggle import load_cpcb_kaggle
from airsentinel.data.clean import clean_measurements
from airsentinel.data.delhi_coords import DELHI_STATION_COORDS
from airsentinel.data.meteo import load_meteo, attach_meteo
from airsentinel.eval.harness import temporal_split
from airsentinel.attribution.schema import build_layer2_json
from airsentinel.models.stgnn import STGNNForecaster

CKPT = REPO_ROOT / "outputs" / "checkpoints" / "stgnn_best.pt"
OUT = REPO_ROOT / "outputs" / "layer2_sample.json"


def _load_frame(cfg) -> pd.DataFrame:
    raw = load_cpcb_kaggle(
        raw_dir=REPO_ROOT / "data/raw/cpcb_kaggle", city=cfg["project"]["city"]
    )
    coord_df = pd.DataFrame(
        [{"station_id": k, "lat": v[0], "lon": v[1]} for k, v in DELHI_STATION_COORDS.items()]
    )
    raw = raw.drop(columns=["lat", "lon"], errors="ignore").merge(coord_df, on="station_id", how="left")
    df = clean_measurements(
        raw, target_col="pm25",
        invalid_values=cfg["data"]["invalid_values"],
        max_gap_interp_h=cfg["data"]["max_gap_interp_h"],
    )
    meteo = load_meteo(
        coord_df,
        start_date=str(cfg["data"]["history_start"])[:10],
        end_date=str(cfg["data"]["history_end"])[:10],
        cache_dir=REPO_ROOT / "data/raw/meteo",
    )
    return attach_meteo(df, meteo), coord_df


def _pick_issue_time(test_df: pd.DataFrame, horizons: list[int]) -> pd.Timestamp:
    """Default issue time: the severe winter hour whose forecasts are fully in-window.

    Picks the datetime maximising cross-station mean observed PM2.5, subject to every
    target time (T_issue + h) existing in the test set, so all three horizons have data.
    """
    dt = pd.to_datetime(test_df["datetime"])
    times = set(dt)
    max_h = max(horizons)
    mean_by_time = test_df.assign(_dt=dt).groupby("_dt")["pm25"].mean().sort_values(ascending=False)
    for t, _ in mean_by_time.items():
        if all((t + pd.Timedelta(hours=h)) in times for h in horizons):
            return t
    # fallback: earliest time with full horizon coverage
    for t in sorted(times):
        if all((t + pd.Timedelta(hours=h)) in times for h in horizons) and (t + pd.Timedelta(hours=max_h)) in times:
            return t
    raise SystemExit("No issue time has full horizon coverage in the test set.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datetime", default=None, help="issue time 'YYYY-MM-DD HH:MM' (default: auto-pick severe hour)")
    ap.add_argument("--resolution-km", type=float, default=None, help="grid spacing (default: config geo.grid_resolution_km)")
    args = ap.parse_args()

    cfg = load_config()
    horizons = cfg["forecast"]["horizons_h"]
    bbox = cfg["geo"]["bbox"]
    city = cfg["project"]["city"]
    resolution_km = args.resolution_km or cfg["geo"].get("grid_resolution_km", 1.0)

    df, coord_df = _load_frame(cfg)
    train_df, test_df = temporal_split(df, cfg["split"]["split_date"])

    if not CKPT.exists():
        raise SystemExit(f"No checkpoint at {CKPT}. Run scripts/train.py first.")
    model = STGNNForecaster.load_checkpoint(CKPT, device="cpu")
    preds = model.predict(train_df, test_df, horizons)  # dict[h] -> array aligned to test_df

    dt = pd.to_datetime(test_df["datetime"])
    sid = test_df["station_id"].to_numpy()
    t_issue = pd.Timestamp(args.datetime) if args.datetime else _pick_issue_time(test_df, horizons)
    print(f"[build_layer2] issue time T = {t_issue}  (horizons {horizons}h)")

    # canonical station order (fixed coords), same for every horizon; IDW drops NaN stations
    canon = coord_df.sort_values("station_id").reset_index(drop=True)
    station_lat = canon["lat"].to_numpy(dtype=float)
    station_lon = canon["lon"].to_numpy(dtype=float)
    sid_order = canon["station_id"].tolist()

    station_forecasts: dict[int, np.ndarray] = {}
    for h in horizons:
        target_time = t_issue + pd.Timedelta(hours=h)
        mask = (dt == target_time).to_numpy()
        vals_by_sid = dict(zip(sid[mask], preds[h][mask]))
        station_forecasts[h] = np.array([vals_by_sid.get(s, np.nan) for s in sid_order], dtype=float)
        have = int(np.sum(~np.isnan(station_forecasts[h])))
        print(f"  {h:>3}h -> target {target_time}: {have}/{len(sid_order)} stations with a forecast")

    js = build_layer2_json(
        city=city,
        target_datetime=str(t_issue),
        horizons_h=horizons,
        station_lat=station_lat,
        station_lon=station_lon,
        station_forecasts=station_forecasts,
        bbox=bbox,
        resolution_km=resolution_km,
        is_simulated_replay=True,  # historical replay, never a live feed (Honesty rule)
    )
    OUT.write_text(js, encoding="utf-8")

    # legible summary
    import json
    payload = json.loads(js)
    cells = payload["cells"]
    vals = [c["forecast_pm25"] for c in cells if c["forecast_pm25"] is not None]
    severe = sum(1 for c in cells if c["forecast_aqi_category"] == "Severe")
    n_grid = len({(c["lat"], c["lon"]) for c in cells})
    print(f"\n[build_layer2] wrote {OUT}")
    print(f"  grid cells: {n_grid}  |  records: {len(cells)} ({len(horizons)} horizons)")
    if vals:
        print(f"  forecast PM2.5 range: {min(vals):.0f}-{max(vals):.0f} ug/m3  |  'Severe' records: {severe}")
    print("  attribution: null (deferred - no source signals wired; see CLAUDE.md Layer 2 / Hard Constraint #3)")


if __name__ == "__main__":
    main()
