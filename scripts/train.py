"""Week 2: train the ST-GNN and add it to the benchmark scoreboard.

Usage:
    python scripts/train.py            # trains ST-GNN, re-scores vs locked baselines

Refuses to be the first thing you run — the baseline table must already exist, because the
ST-GNN's only job is to beat it (CLAUDE.md Hard Constraint #2).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from airsentinel.config import load_config  # noqa: E402

BENCHMARK_CSV = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.csv"


def main() -> None:
    if not BENCHMARK_CSV.exists():
        raise SystemExit(
            "Baseline scoreboard not found. Run `python scripts/run_baselines.py` first — "
            "the ST-GNN must beat a LOCKED baseline (CLAUDE.md Hard Constraint #2)."
        )
    cfg = load_config()
    _ = cfg  # used once model is implemented
    # TODO(Week2):
    #   1. load + window data, build station graph (airsentinel.graph.build_station_graph)
    #   2. STGNNForecaster(graph, cfg['model']).fit(train)
    #   3. evaluate_forecaster(...) and append to the existing baseline results
    #   4. re-write benchmark_table.{csv,md} including the stgnn row + impr_vs_persistence
    raise NotImplementedError("Implement ST-GNN training + re-benchmark (Week 2).")


if __name__ == "__main__":
    main()
