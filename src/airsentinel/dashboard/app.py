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

import json
from pathlib import Path

import pandas as pd

try:
    import streamlit as st
except ImportError:  # allow import without streamlit installed
    st = None

try:
    import pydeck as pdk
except ImportError:
    pdk = None

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_CSV = REPO_ROOT / "outputs" / "benchmarks" / "benchmark_table.csv"
LAYER2_JSON = REPO_ROOT / "outputs" / "layer2_sample.json"
AGENT_JSON = REPO_ROOT / "outputs" / "agent_output.json"

# import the single source of truth for AQI colours/bands
import sys
sys.path.insert(0, str(REPO_ROOT / "src"))
from airsentinel.aqi import pm25_to_color  # noqa: E402


def _load_layer2() -> dict | None:
    if not LAYER2_JSON.exists():
        return None
    return json.loads(LAYER2_JSON.read_text(encoding="utf-8"))


def render_grid_map(layer2: dict, horizon_h: int) -> None:
    """ScatterplotLayer of the IDW forecast grid for one horizon, coloured by AQI band."""
    cells = [c for c in layer2["cells"] if c["horizon_h"] == horizon_h and c["forecast_pm25"] is not None]
    if not cells:
        st.info(f"No grid cells for {horizon_h}h.")
        return
    df = pd.DataFrame(cells)
    df["color"] = df["forecast_pm25"].map(pm25_to_color)
    view = pdk.ViewState(latitude=float(df["lat"].mean()), longitude=float(df["lon"].mean()), zoom=9.2)
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius=450,
        opacity=0.6,
        pickable=True,
    )
    tooltip = {"text": "{zone_id}\nPM2.5: {forecast_pm25} ug/m3\n{forecast_aqi_category}"}
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip,
                             map_style="road"))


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

    # 2) Forecast grid map — Layer 2 IDW output.
    st.header("2 · Forecast grid map")
    layer2 = _load_layer2()
    if layer2 is None:
        st.info("Run `python scripts/build_layer2.py` to generate `outputs/layer2_sample.json`.")
    elif pdk is None:
        st.info("pip install pydeck to render the map.")
    else:
        if layer2.get("is_simulated_replay"):
            st.caption(f"Replayed snapshot — forecasts issued at **{layer2['generated_for_datetime']}** "
                       "(historical replay, not a live feed).")
        horizons = sorted({c["horizon_h"] for c in layer2["cells"]})
        h = st.radio("Forecast horizon", horizons, format_func=lambda x: f"{x}h", horizontal=True)
        render_grid_map(layer2, h)
        # CPCB AQI legend
        st.caption("AQI bands: " + " · ".join(
            f"{k}" for k in ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]))

    # 3) Source attribution (gradient-based; meteorology / biomass-fire / traffic-industry).
    st.header("3 · Source attribution")
    if layer2 is None:
        st.info("Build the Layer-2 JSON first (see panel 2).")
    else:
        h = sorted({c["horizon_h"] for c in layer2["cells"]})[0]
        attr_cells = [c for c in layer2["cells"] if c["horizon_h"] == h and c.get("attribution")]
        if not attr_cells:
            st.info("Attribution not present in this JSON (run `build_layer2.py` without --no-attribution).")
        else:
            import numpy as _np
            keys = ["meteorology", "biomass_fire", "traffic_industry"]
            means = {k: float(_np.mean([c["attribution"][k] for c in attr_cells])) for k in keys}
            cols = st.columns(3)
            labels = {"meteorology": "Meteorology (dispersion)",
                      "biomass_fire": "Biomass fire (VIIRS)",
                      "traffic_industry": "Traffic/industry (NO₂/CO/SO₂)"}
            for col, k in zip(cols, keys):
                col.metric(labels[k], f"{means[k]*100:.0f}%")
            st.caption(f"City-wide mean over grid cells at {h}h. Gradient×input attribution on the "
                       "ST-GNN features (saliency, not exact Shapley) — see attribution/shap_attrib.py. "
                       "Biomass = 0 until the model is retrained with the VIIRS fire feature.")

    st.header("4 · Agent: enforcement + advisory")
    if not AGENT_JSON.exists():
        st.info("Run `python scripts/run_agent.py` to generate `outputs/agent_output.json` "
                "(Groq, free). The agent reads only the Layer-2 JSON — every number is traceable.")
    else:
        agent = json.loads(AGENT_JSON.read_text(encoding="utf-8"))
        st.caption(f"Generated by the **{agent.get('provider','groq')}** agent from the Layer-2 JSON. "
                   "Ranking is computed in Python; the LLM only phrases/translates (Hard Constraint #3).")
        st.subheader("Enforcement priorities")
        st.dataframe(pd.DataFrame(agent["enforcement_ranked"]), use_container_width=True)
        with st.expander("LLM-phrased recommendations (numbers cited from the table above)"):
            st.markdown(agent["enforcement_text"])
        st.subheader("Citizen advisory — top zone")
        adv = agent["advisory"]
        c_en, c_hi = st.columns(2)
        c_en.markdown(f"**English**\n\n{adv.get('en','')}")
        c_hi.markdown(f"**हिन्दी (Hindi)**\n\n{adv.get('hi','')}")


if __name__ == "__main__":
    main()
