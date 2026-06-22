"""AirSentinel dashboard — the command-center demo (CLAUDE.md Section 8 / Week 3-4).

Launch: streamlit run src/airsentinel/dashboard/app.py
Must show, in priority order:
  1. The benchmark scoreboard (persistence -> ours, % at 72h) — the Technical Excellence proof.
  2. The 1km forecast grid map of Delhi, color-coded by AQI (pydeck).
  3. Click-into-zone source attribution (SHAP buckets).
  4. The agent's grounded enforcement ranking + bilingual advisory, with citations.

Keep this minimal until the core pipeline is done. A clear scoreboard beats a fancy map.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    import streamlit as st
except ImportError:  # allow import without streamlit installed
    st = None

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_CSV = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.csv"


def main() -> None:
    if st is None:
        raise ImportError("pip install streamlit pydeck, then `streamlit run` this file.")

    st.set_page_config(page_title="AirSentinel — Delhi", layout="wide")
    st.title("AirSentinel — Anticipatory Air Quality Intelligence (Delhi)")
    st.caption("ET AI Hackathon 2.0 · PS5 · prototype. Demo replays historical data (simulated 'live').")

    # 1) Benchmark scoreboard — most important panel.
    st.header("1 · Forecast accuracy vs baselines")
    if BENCHMARK_CSV.exists():
        st.dataframe(pd.read_csv(BENCHMARK_CSV), use_container_width=True)
    else:
        st.info("Run `python scripts/run_baselines.py` to generate the benchmark table.")

    # 2-4) TODO(Week3-4): map grid (pydeck), zone attribution, agent panel.
    st.header("2 · Forecast grid map")
    st.info("TODO(Week3): render 1km IDW forecast grid over Delhi with pydeck.")
    st.header("3 · Source attribution")
    st.info("TODO(Week3): SHAP buckets for the selected zone.")
    st.header("4 · Agent: enforcement + advisory")
    st.info("TODO(Week4): grounded ranking + bilingual advisory with citations.")


if __name__ == "__main__":
    main()
