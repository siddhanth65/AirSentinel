"""Week 1 deliverable: the baseline scoreboard (CLAUDE.md Section 6, Hard Constraint #2).

This is the FIRST thing that must work. It builds persistence + ARIMA, scores them on a
temporal split, and writes outputs/benchmarks/benchmark_table.{csv,md}.

Usage:
    python scripts/run_baselines.py --synthetic      # smoke-test the pipeline (Day 1)
    python scripts/run_baselines.py                  # real Delhi data (once openaq.py is done)

The --synthetic path uses generated data ONLY to prove the harness runs end-to-end. Its
numbers are meaningless and must never be reported (Hard Constraint #5).
"""
from __future__ import annotations

import argparse
import warnings

# suppress statsmodels FutureWarning / ValueWarning about non-datetime index in ARIMA
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
import sys
from pathlib import Path

# make src/ importable without installing the package
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from airsentinel.config import load_config, resolve_path  # noqa: E402
from airsentinel.baselines import (  # noqa: E402
    PersistenceForecaster,
    SeasonalNaiveForecaster,
    ARIMAForecaster,
    DLinearForecaster,
)
from airsentinel.eval import temporal_split, evaluate_forecaster, benchmark_table  # noqa: E402


def _df_to_markdown(df) -> str:
    """Render a DataFrame as a GitHub markdown table without the optional `tabulate` dep."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join("" if v is None else str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows]) + "\n"


def _load_raw(cfg: dict, max_stations: int | None):
    """Source-switched raw loader. cfg['data']['source'] in {openaq, cpcb_kaggle}."""
    source = cfg["data"].get("source", "openaq")
    if source == "cpcb_kaggle":
        from airsentinel.data.cpcb_kaggle import load_cpcb_kaggle
        df = load_cpcb_kaggle(
            raw_dir=resolve_path(cfg, f"{cfg['data']['raw_dir']}/cpcb_kaggle"),
            city=cfg["project"]["city"],
        )
        if max_stations:
            keep = df["station_id"].drop_duplicates().head(max_stations)
            df = df[df["station_id"].isin(keep)]
            print(f"[run_baselines] capped to {len(keep)} stations (--max-stations)")
        return df
    if source == "openaq":
        from airsentinel.data.openaq import fetch_delhi_stations, fetch_measurements
        start = cfg["data"].get("openaq_start", cfg["data"]["history_start"])
        end = cfg["data"].get("openaq_end", cfg["data"]["history_end"])
        stations = fetch_delhi_stations(
            bbox=cfg["geo"]["bbox"],
            parameters=[cfg["forecast"]["target"]],
            active_after=start,
            active_before=end,
        )
        if max_stations:
            if "last" in stations.columns:
                stations = stations.sort_values("last", ascending=False)
            stations = stations.head(max_stations)
            print(f"[run_baselines] capped to {len(stations)} most-active stations (--max-stations)")
        return fetch_measurements(
            stations, start, end,
            cache_dir=resolve_path(cfg, cfg["data"]["raw_dir"]),
        )
    raise ValueError(f"unknown data.source={source!r} (expected openaq | cpcb_kaggle)")


def load_data(cfg: dict, synthetic: bool, max_stations: int | None = None):
    if synthetic:
        from airsentinel.data import make_synthetic_delhi
        print("[run_baselines] WARNING: using SYNTHETIC data - numbers are NOT reportable.")
        return make_synthetic_delhi()
    from airsentinel.data.clean import clean_measurements
    raw = _load_raw(cfg, max_stations)
    return clean_measurements(
        raw,
        target_col=cfg["forecast"]["target"],
        invalid_values=cfg["data"]["invalid_values"],
        max_gap_interp_h=cfg["data"]["max_gap_interp_h"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data (smoke test only)")
    ap.add_argument("--max-stations", type=int, default=None,
                    help="cap number of stations (fast Week-1 lock; omit for full network)")
    args = ap.parse_args()

    cfg = load_config()
    horizons = cfg["forecast"]["horizons_h"]
    target = cfg["forecast"]["target"]

    df = load_data(cfg, args.synthetic, max_stations=args.max_stations)
    train, test = temporal_split(df, cfg["split"]["split_date"], time_col="datetime")
    print(f"[run_baselines] train rows={len(train)} test rows={len(test)} horizons={horizons}")

    results = []
    results.append(evaluate_forecaster(PersistenceForecaster(), train, test, horizons, target))
    season_h = cfg.get("baselines", {}).get("seasonal_naive_h", 168)
    results.append(
        evaluate_forecaster(
            SeasonalNaiveForecaster(season_h=season_h), train, test, horizons, target
        )
    )
    try:
        results.append(
            evaluate_forecaster(
                ARIMAForecaster(order=tuple(cfg["baselines"]["arima_order"])),
                train, test, horizons, target,
            )
        )
    except ImportError as e:
        print(f"[run_baselines] SKIPPING ARIMA baseline: {e}")
        print("[run_baselines] (install statsmodels to include it - required before reporting)")

    # DLinear (AAAI'23) — strong simple baseline; closed-form ridge, no GPU
    win = cfg.get("model", {}).get("input_window_h", 72)
    results.append(
        evaluate_forecaster(DLinearForecaster(input_window=win), train, test, horizons, target)
    )

    table = benchmark_table(results, baseline_name="persistence", metric="rmse")
    print("\n=== BASELINE SCOREBOARD (RMSE) ===")
    print(table.to_string(index=False))

    out_csv = resolve_path(cfg, f"{cfg['outputs']['benchmark_dir']}/benchmark_table.csv")
    out_md = resolve_path(cfg, f"{cfg['outputs']['benchmark_dir']}/benchmark_table.md")
    table.to_csv(out_csv, index=False)
    out_md.write_text(_df_to_markdown(table), encoding="utf-8")
    print(f"\n[run_baselines] wrote {out_csv}")
    print(f"[run_baselines] wrote {out_md}")
    if args.synthetic:
        print("[run_baselines] Reminder: replace synthetic data with real Delhi data before reporting.")


if __name__ == "__main__":
    main()
