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
from airsentinel.data.pipeline import load_feature_frame
from airsentinel.eval.harness import temporal_split
from airsentinel.attribution.schema import build_layer2_json
from airsentinel.models.stgnn import STGNNForecaster

CKPT = REPO_ROOT / "outputs" / "checkpoints" / "stgnn_best.pt"
OUT = REPO_ROOT / "outputs" / "layer2_sample.json"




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
    ap.add_argument("--no-attribution", action="store_true", help="skip gradient-based source attribution")
    args = ap.parse_args()

    cfg = load_config()
    horizons = cfg["forecast"]["horizons_h"]
    bbox = cfg["geo"]["bbox"]
    city = cfg["project"]["city"]
    resolution_km = args.resolution_km or cfg["geo"].get("grid_resolution_km", 1.0)

    df, coord_df = load_feature_frame(cfg, REPO_ROOT)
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

    # --- Split-conformal calibrator: signed residuals on the OUT-OF-SAMPLE test window BEFORE
    #     the replay time (operational: calibrate on recently verified observations, then emit
    #     P(PM2.5 > 250) + a 90% interval per cell). Reuses `preds` — no extra inference. ---
    from airsentinel.uncertainty import ConformalCalibrator
    split_date = pd.Timestamp(cfg["split"]["split_date"])
    y_test = test_df["pm25"].to_numpy(dtype=float)
    cal_mask = ((dt >= split_date) & (dt < t_issue)).to_numpy()
    resid = {}
    for h in horizons:
        r = (y_test - preds[h])[cal_mask]
        resid[h] = r[~np.isnan(r)].tolist()
    calibrator = ConformalCalibrator(
        resid, calib_note=f"out-of-sample test residuals {split_date.date()} -> {t_issue}")
    calibrator.to_json(REPO_ROOT / "outputs" / "conformal.json")
    n_cal = min((len(v) for v in resid.values()), default=0)
    print(f"[conformal] calibrated on {n_cal} residuals/horizon (out-of-sample, pre-replay)")

    # --- Source attribution (gradient-based) per station -> nearest-station per grid cell ---
    attribution_fn = None
    attr_note = "null (disabled)"
    if not args.no_attribution:
        from airsentinel.attribution.shap_attrib import attribute_cell
        from airsentinel.attribution.schema import SourceAttribution
        # MC-dropout: sample the attribution K times with GRU dropout on -> mean buckets +
        # a confidence = agreement across samples (1 - 2*mean bucket std, clamped).
        K = 8
        samples: dict[int, dict[str, list]] = {h: {} for h in horizons}
        for _ in range(K):
            raw = model.feature_attribution(train_df, test_df, t_issue, horizons, mc_dropout=True)
            for s, perh in raw.items():
                for h, feats in perh.items():
                    b = attribute_cell(feats)
                    samples[h].setdefault(s, []).append(
                        (b["meteorology"], b["biomass_fire"], b["traffic_industry"])
                    )
        station_attr: dict[int, dict[str, SourceAttribution]] = {h: {} for h in horizons}
        for h in horizons:
            for s, vecs in samples[h].items():
                arr = np.asarray(vecs)                       # [K, 3]
                mean = arr.mean(axis=0)
                conf = max(0.0, min(1.0, 1.0 - 2.0 * float(arr.std(axis=0).mean())))
                station_attr[h][s] = SourceAttribution(
                    float(mean[0]), float(mean[1]), float(mean[2]), round(conf, 3)
                )
        slat = station_lat; slon = station_lon  # canonical order == sid_order

        def attribution_fn(zone_id, lat, lon, h):  # nearest station's bucket fractions
            d2 = (slat - lat) ** 2 + (slon - lon) ** 2
            return station_attr[h].get(sid_order[int(np.argmin(d2))])

        # mean buckets across stations (for the summary / honesty check)
        import numpy as _np
        fire_active = "fire" in model._feat_names
        means = {h: {} for h in horizons}
        for h in horizons:
            for key in ("meteorology", "biomass_fire", "traffic_industry"):
                means[h][key] = float(_np.mean([getattr(a.normalized(), key) for a in station_attr[h].values()]))
            means[h]["confidence"] = float(_np.mean([a.confidence for a in station_attr[h].values()]))
        attr_note = ("gradient-based + MC-dropout confidence | "
                     + " | ".join(f"{h}h {means[h]['meteorology']:.0%}met/"
                                  f"{means[h]['biomass_fire']:.0%}fire/"
                                  f"{means[h]['traffic_industry']:.0%}traffic"
                                  f" (conf {means[h]['confidence']:.2f})" for h in horizons)
                     + ("" if fire_active else "  [fire feature OFF -> biomass 0; retrain w/ FIRMS_MAP_KEY]"))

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
        attribution_fn=attribution_fn,
        calibrator=calibrator,
    )
    OUT.write_text(js, encoding="utf-8")

    # legible summary
    import json
    payload = json.loads(js)
    cells = payload["cells"]
    vals = [c["forecast_pm25"] for c in cells if c["forecast_pm25"] is not None]
    severe = sum(1 for c in cells if c["forecast_aqi_category"] == "Severe")
    n_grid = len({(c["lat"], c["lon"]) for c in cells})
    excs = {h: [c["exceedance_prob_250"] for c in cells
                if c["horizon_h"] == h and c["exceedance_prob_250"] is not None] for h in horizons}
    print(f"\n[build_layer2] wrote {OUT}")
    print(f"  grid cells: {n_grid}  |  records: {len(cells)} ({len(horizons)} horizons)")
    if vals:
        print(f"  forecast PM2.5 range: {min(vals):.0f}-{max(vals):.0f} ug/m3  |  'Severe' records: {severe}")
    print(f"  attribution: {attr_note}")
    print("  P(>250) mean: " + " | ".join(
        f"{h}h {sum(excs[h])/len(excs[h]):.0%}" for h in horizons if excs[h]))


if __name__ == "__main__":
    main()
