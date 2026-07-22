"""AirSentinel dashboard — the command-center demo (CLAUDE.md Section 8 / Week 3-4).

Launch: streamlit run src/airsentinel/dashboard/app.py  (or python scripts/run_dashboard.py)

Dark cockpit aesthetic: off-black surfaces, one cyan accent for chrome, monospaced numbers;
the AQI green->maroon ramp carries the data, the UI chrome stays neutral. Five panels:
  1. Forecast-accuracy scoreboard vs baselines, incl. the winter / severe-episode / onset
     story (the Technical-Excellence proof)
  2. 1km forecast grid map of Delhi, AQI-coloured, calibrated P(Severe) per cell
  3. Source attribution (meteorology / biomass-fire / traffic) + MC-dropout confidence
  4. Anticipatory impact: people in Severe air + person-hours of exposure + onset lead time
  5. Grounded LLM agent: enforcement ranking + multilingual (EN/HI/TA/BN/PA) advisory
"""
from __future__ import annotations

import json
import sys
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
REGIME_MD = REPO_ROOT / "outputs" / "benchmarks" / "regime_breakdown.md"
EARLY_WARNING_MD = REPO_ROOT / "docs" / "EARLY_WARNING.md"
HEALTH_IMPACT_MD = REPO_ROOT / "docs" / "HEALTH_IMPACT.md"
LAYER2_JSON = REPO_ROOT / "outputs" / "layer2_sample.json"
AGENT_JSON = REPO_ROOT / "outputs" / "agent_output.json"

sys.path.insert(0, str(REPO_ROOT / "src"))
from airsentinel.aqi import pm25_to_color  # noqa: E402
from airsentinel.impact import severe_exposure  # noqa: E402

ACCENT = "#38bdf8"
POS = "#22c55e"  # green = positive (RMSE reduction), per ui-ux-pro-max OLED palette

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=JetBrains+Mono:wght@500;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
  --as-border: #16202e;
  --as-radius: 14px;
  --as-radius-sm: 12px;
}

html, body, [class*="css"], [data-testid="stMarkdownContainer"],
[data-testid="stRadio"] *, [data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
  font-family:'IBM Plex Sans',system-ui,sans-serif;
}
#MainMenu, footer, [data-testid="stToolbar"] {visibility:hidden;}
.block-container {padding-top:1.1rem; padding-bottom:2rem; max-width:1500px;}
[data-testid="stMetricValue"], .as-mono {font-family:'JetBrains Mono',ui-monospace,monospace; font-weight:700;}
[data-testid="stMetricLabel"] {color:#8aa0b6; font-weight:500;}
[data-testid="stDataFrame"] {
  border:1px solid var(--as-border); border-radius:var(--as-radius); overflow:hidden;
  font-family:'JetBrains Mono',ui-monospace,monospace;
}
[data-testid="stExpander"] {
  border:1px solid var(--as-border) !important; border-radius:var(--as-radius-sm) !important;
  overflow:hidden;
}
[data-testid="stExpander"] summary {font-weight:500;}
* {transition:background-color .18s ease, border-color .18s ease, color .18s ease;}
:focus-visible {outline:2px solid #38bdf8; outline-offset:2px;}
.as-band {border:1px solid var(--as-border); background:linear-gradient(180deg,#0c1422,#060b14);
  border-radius:var(--as-radius); padding:16px 20px; margin:2px 0 14px;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.03);}
.as-title {font-family:'Space Grotesk',system-ui,sans-serif; font-size:1.65rem; font-weight:700;
  letter-spacing:-0.02em; color:#f8fafc; margin:0;}
.as-accent {color:#38bdf8; text-shadow:0 0 14px rgba(56,189,248,.35);}
.as-sub {color:#94a3b8; font-size:0.86rem; margin-top:2px;}
.as-chip {display:inline-block; border:1px solid var(--as-border); background:#0a1220; border-radius:999px;
  padding:5px 13px; margin:6px 8px 0 0; font-size:0.78rem; color:#cbd5e1;
  font-family:'JetBrains Mono',ui-monospace,monospace; font-weight:500;}
.as-chip b {color:#f8fafc;}
.as-h {font-family:'Space Grotesk',system-ui,sans-serif; font-size:0.82rem; font-weight:600;
  letter-spacing:0.16em; text-transform:uppercase; color:#9fb3c8; border-left:3px solid #38bdf8;
  padding-left:11px; margin:26px 0 12px; cursor:default;}
.as-note {color:#94a3b8; font-size:0.82rem; line-height:1.55;}
.as-kpis {display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:4px 0 2px;}
.as-tile {border:1px solid var(--as-border); background:linear-gradient(180deg,#0b1422,#070d18);
  border-radius:var(--as-radius-sm); padding:16px 18px; box-shadow:inset 0 1px 0 rgba(255,255,255,.03);}
.as-tile .v {font-family:'Space Grotesk',system-ui,sans-serif; font-size:2.3rem; font-weight:700;
  line-height:1; color:#22c55e; text-shadow:0 0 18px rgba(34,197,94,.30);}
.as-tile .k {color:#8aa0b6; font-size:0.78rem; margin-top:8px; letter-spacing:0.04em;}
.as-tile .s {color:#64748b; font-family:'JetBrains Mono',ui-monospace,monospace; font-size:0.78rem;
  margin-top:3px;}
.as-tile.as-advisory {padding:16px 18px 18px;}
.as-tile.as-advisory h4 {font-family:'Space Grotesk',system-ui,sans-serif; font-size:0.92rem;
  font-weight:700; color:#f8fafc; margin:0 0 8px;}
.as-tile.as-advisory p {font-family:'IBM Plex Sans',system-ui,sans-serif; font-size:0.88rem;
  line-height:1.6; color:#cbd5e1; margin:0; white-space:pre-wrap;}
.as-footer {margin-top:28px; padding-top:12px; border-top:1px solid var(--as-border);
  font-family:'JetBrains Mono',ui-monospace,monospace; font-size:11px; color:#64748b;
  letter-spacing:.03em; text-align:center;}
@media (max-width:760px){.as-kpis{grid-template-columns:1fr;}}
@media (prefers-reduced-motion:reduce){*{transition:none !important;}}
</style>
"""


def _section(label: str) -> None:
    st.markdown(f'<div class="as-h">{label}</div>', unsafe_allow_html=True)


def _load_json(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _regime_headline() -> dict | None:
    """Parse the computed regime_breakdown.md (written by scripts/rescore.py) for the two
    decision-relevant 72h numbers: winter improvement and severe-episode improvement.
    Returns None if the artifact is missing or its format changed (panel simply hides)."""
    if not REGIME_MD.exists():
        return None
    try:
        overall, episodes = REGIME_MD.read_text(encoding="utf-8").split("## High-pollution episodes")
        out = {}
        for line in overall.splitlines():
            cells = [c.strip() for c in line.split("|")]
            if len(cells) > 7 and cells[1] == "B. WINTER ONLY" and cells[2] == "72h":
                out["winter_72h_impr"] = cells[7]
        for line in episodes.splitlines():
            cells = [c.strip() for c in line.split("|")]
            if len(cells) > 5 and cells[1] == "A. FULL TEST" and cells[2] == "72h":
                out["episode_72h_stgnn"] = cells[5]  # e.g. "183.03 (+7.8%)"
        return out if len(out) == 2 else None
    except Exception:
        return None


def _onset_recall_72h() -> str | None:
    """Parse the computed EARLY_WARNING.md onset table for the 72h ST-GNN onset recall."""
    if not EARLY_WARNING_MD.exists():
        return None
    in_onsets = False
    for line in EARLY_WARNING_MD.read_text(encoding="utf-8").splitlines():
        if line.startswith("## Episode ONSETS"):
            in_onsets = True
        if in_onsets and line.strip().startswith("| 72h"):
            cells = [c.strip().strip("*") for c in line.split("|")]
            if len(cells) > 4:
                return cells[4]  # e.g. "0.22"
    return None


def render_grid_map(layer2: dict, horizon_h: int) -> None:
    """ScatterplotLayer of the IDW forecast grid for one horizon, coloured by AQI value."""
    cells = [c for c in layer2["cells"] if c["horizon_h"] == horizon_h and c["forecast_pm25"] is not None]
    if not cells:
        st.info(f"No grid cells for {horizon_h}h.")
        return
    df = pd.DataFrame(cells)
    df["color"] = df["forecast_pm25"].map(pm25_to_color)
    # exceedance probability + 90% interval for the tooltip (calibrated, split-conformal)
    df["p_severe"] = [f"{c.get('exceedance_prob_250')*100:.0f}%"
                      if c.get("exceedance_prob_250") is not None else "n/a" for c in cells]
    df["pi90"] = [f"{c.get('pi90_low')}-{c.get('pi90_high')}"
                  if c.get("pi90_low") is not None else "n/a" for c in cells]
    view = pdk.ViewState(latitude=float(df["lat"].mean()), longitude=float(df["lon"].mean()), zoom=9.2)
    layer = pdk.Layer(
        "ScatterplotLayer", data=df, get_position="[lon, lat]",
        get_fill_color="color", get_radius=500, opacity=0.72, pickable=True,
    )
    tooltip = {"text": "{zone_id}\nPM2.5: {forecast_pm25} ug/m3  ({forecast_aqi_category})\n"
                       "P(Severe >250): {p_severe}\n90% interval: {pi90} ug/m3"}
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip,
                             map_style="dark"))


def _header() -> None:
    st.markdown(
        '<div class="as-band">'
        '<div class="as-title">Air<span class="as-accent">Sentinel</span> '
        '&nbsp;<span style="font-weight:500;color:#8aa0b6;font-size:1rem;">'
        'Anticipatory Air-Quality Intelligence · Delhi</span></div>'
        '<div class="as-sub">From reactive monitoring to anticipatory intervention. '
        'ET AI Hackathon · PS5. Demo replays historical CPCB data (simulated live).</div>'
        '<div style="margin-top:6px;">'
        '<span class="as-chip"><b>38</b> CPCB stations</span>'
        '<span class="as-chip">horizons <b>24 / 48 / 72h</b></span>'
        '<span class="as-chip">grid <b>1 km</b></span>'
        '<span class="as-chip">ST-GNN + ERA5 + VIIRS fire</span>'
        '<span class="as-chip"><b>1.72M</b> deaths in 2022 (Lancet Countdown 2025)</span>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def _scoreboard() -> None:
    _section("1 · Forecast accuracy vs baselines")
    if not BENCHMARK_CSV.exists():
        st.info("Run `python scripts/run_baselines.py` then `train.py` to generate the benchmark table.")
        return
    df = pd.read_csv(BENCHMARK_CSV)
    row = df[df["model"] == "stgnn"]
    if not row.empty:
        r = row.iloc[0]
        tiles = ""
        for h in (24, 48, 72):
            impr = float(r.get(f"impr_vs_persistence_{h}h_%", float("nan")))
            rmse = float(r.get(f"rmse_{h}h", float("nan")))
            tiles += (f'<div class="as-tile"><div class="v">{impr:+.1f}%</div>'
                      f'<div class="k">{h}h RMSE reduction vs persistence</div>'
                      f'<div class="s">{rmse:.1f} µg/m³ RMSE</div></div>')
        st.markdown(f'<div class="as-kpis">{tiles}</div>', unsafe_allow_html=True)

    # Where it counts: the decision-relevant regimes (parsed from the computed
    # regime_breakdown.md / EARLY_WARNING.md artifacts — never hardcoded).
    regime = _regime_headline()
    onset = _onset_recall_72h()
    if regime and onset:
        ep = regime["episode_72h_stgnn"]
        ep_impr = ep[ep.find("(") + 1:ep.find(")")] if "(" in ep else ep
        tiles2 = (
            f'<div class="as-tile"><div class="v">{regime["winter_72h_impr"]}</div>'
            f'<div class="k">72h RMSE reduction — winter focus season (Oct–Feb)</div>'
            f'<div class="s">the season enforcement is for</div></div>'
            f'<div class="as-tile"><div class="v">{ep_impr}</div>'
            f'<div class="k">72h RMSE reduction on Severe hours (&gt;250 µg/m³)</div>'
            f'<div class="s">only model beating persistence here — DLinear loses</div></div>'
            f'<div class="as-tile"><div class="v">{float(onset)*100:.0f}%</div>'
            f'<div class="k">of clean→Severe onsets flagged 72h ahead</div>'
            f'<div class="s">persistence onset recall: 0 (structurally blind)</div></div>'
        )
        st.markdown('<div class="as-note" style="margin-bottom:6px;"><b>Where it counts</b> — '
                    'the flat table below is diluted by the clean-air COVID tail; these are the '
                    'regimes intervention decisions live in:</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="as-kpis">{tiles2}</div>', unsafe_allow_html=True)

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown('<div class="as-note">Real Delhi CPCB (38 stations, 2015-2020), strict temporal '
                'split, shared support mask (like-for-like). Largest, honest edge at the hardest '
                '72h horizon. Delhi context: the official IITM/CEEW-audited early-warning system '
                'predicted 5 of 14 severe days in winter 2024-25, and GRAP was triggered on '
                'observed — not forecast — AQI (CEEW, Oct 2025; see docs/POSITIONING.md).'
                '</div>', unsafe_allow_html=True)


def _attribution(layer2: dict) -> None:
    _section("3 · Source attribution")
    h = sorted({c["horizon_h"] for c in layer2["cells"]})[-1]  # foreground the 72h story
    attr_cells = [c for c in layer2["cells"] if c["horizon_h"] == h and c.get("attribution")]
    if not attr_cells:
        st.info("Attribution not in this JSON (run `build_layer2.py` without --no-attribution).")
        return
    import numpy as _np
    keys = ["meteorology", "biomass_fire", "traffic_industry"]
    labels = {"meteorology": "Meteorology (dispersion)", "biomass_fire": "Biomass fire (VIIRS)",
              "traffic_industry": "Traffic / industry (NO₂·CO·SO₂)"}
    means = {k: float(_np.mean([c["attribution"][k] for c in attr_cells])) for k in keys}
    for col, k in zip(st.columns(3), keys):
        col.metric(labels[k], f"{means[k]*100:.0f}%")
    confs = [c["attribution"].get("confidence") for c in attr_cells
             if c["attribution"].get("confidence") is not None]
    conf_txt = f" · MC-dropout confidence {sum(confs)/len(confs):.2f}" if confs else ""
    st.markdown(f'<div class="as-note">City-wide mean over grid cells at {h}h{conf_txt}. '
                "Gradient×input attribution on the ST-GNN inputs (saliency, not exact Shapley); "
                "biomass = VIIRS fire, traffic = station NO₂/CO/SO₂. Validated vs published Delhi "
                "source apportionment in docs/ATTRIBUTION_VALIDATION.md.</div>", unsafe_allow_html=True)


def _impact(layer2: dict) -> None:
    """Anticipatory impact: who the forecast warns, how early — the business-impact panel.
    Exposure numbers computed live from the Layer-2 JSON via airsentinel.impact (the same
    code path as scripts/health_impact.py); onset recall parsed from the computed
    docs/EARLY_WARNING.md. Nothing hardcoded."""
    exp = severe_exposure(layer2["cells"])
    if not exp["horizons"]:
        return
    _section("4 · Anticipatory impact — who this warns, and how early")
    h_max = exp["horizons"][-1]
    onset = _onset_recall_72h()
    tiles = (
        f'<div class="as-tile"><div class="v">{exp["people_by_h"][h_max]/1e6:.1f} M</div>'
        f'<div class="k">people forecast in Severe air at {h_max}h</div>'
        f'<div class="s">uniform-density over NCT Delhi (19.5 M, cited)</div></div>'
        f'<div class="as-tile"><div class="v">{exp["person_hours_outlook"]/1e6:.0f} M</div>'
        f'<div class="k">person-hours of Severe exposure, {exp["horizons"][0]}→{h_max}h outlook</div>'
        f'<div class="s">trapezoid between forecast snapshots</div></div>'
    )
    if onset:
        tiles += (
            f'<div class="as-tile"><div class="v">{float(onset)*100:.0f}%</div>'
            f'<div class="k">of clean→Severe onsets flagged 72h ahead</div>'
            f'<div class="s">reactive monitoring gets 0h of lead time</div></div>'
        )
    st.markdown(f'<div class="as-kpis">{tiles}</div>', unsafe_allow_html=True)
    st.markdown('<div class="as-note">A reactive system acts at 0h — after ~19.5M people are '
                'already breathing Severe air. This forecast buys up to 72h to act first. '
                'Exposure ≠ mortality; method + caveats in docs/HEALTH_IMPACT.md and '
                'docs/EARLY_WARNING.md.</div>', unsafe_allow_html=True)
    if HEALTH_IMPACT_MD.exists() or EARLY_WARNING_MD.exists():
        with st.expander("Full computed reports (health exposure + severe-episode early warning)"):
            if HEALTH_IMPACT_MD.exists():
                st.markdown(HEALTH_IMPACT_MD.read_text(encoding="utf-8"))
            if EARLY_WARNING_MD.exists():
                st.markdown(EARLY_WARNING_MD.read_text(encoding="utf-8"))


def _agent() -> None:
    _section("5 · Agent — enforcement priorities + citizen advisory")
    agent = _load_json(AGENT_JSON)
    if agent is None:
        st.info("Run `python scripts/run_agent.py` (Groq, free) to generate the agent output. "
                "It reads only the Layer-2 JSON — every number is traceable.")
        return
    st.markdown(f'<div class="as-note">Generated by the <b>{agent.get("provider","groq")}</b> agent '
                "from the Layer-2 JSON. Ranking is deterministic Python; the LLM only phrases and "
                "translates — it never invents a number (Hard Constraint #3).</div>",
                unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(agent["enforcement_ranked"]), use_container_width=True, hide_index=True)
    with st.expander("LLM-phrased recommendations (numbers cited from the table above)"):
        st.markdown(agent["enforcement_text"])
    adv = agent["advisory"]
    # Delhi is multilingual — render every language present in the agent output (each is a
    # validated, faithful translation of the SAME grounded English advisory).
    titles = {"en": "Citizen advisory — English", "hi": "नागरिक सलाह — हिन्दी",
              "ta": "குடிமக்கள் அறிவுரை — தமிழ்", "bn": "নাগরিক পরামর্শ — বাংলা",
              "pa": "ਨਾਗਰਿਕ ਸਲਾਹ — ਪੰਜਾਬੀ", "ur": "شہری مشورہ — اردو"}
    langs = [k for k in adv if k != "zone" and adv[k]]
    for i in range(0, len(langs), 2):
        row = langs[i:i + 2]
        for col, lang in zip(st.columns(len(row)), row):
            col.markdown(
                f'<div class="as-tile as-advisory"><h4>{titles.get(lang, lang)}</h4>'
                f'<p>{adv[lang]}</p></div>',
                unsafe_allow_html=True,
            )
    if len(langs) > 2:
        st.markdown('<div class="as-note">One grounded English advisory, LLM-translated and '
                    'script-validated into Delhi\'s major languages — same numbers in every '
                    'language, all traceable to the Layer-2 JSON.</div>', unsafe_allow_html=True)


def main() -> None:
    if st is None:
        raise ImportError("pip install streamlit pydeck, then `streamlit run` this file.")

    st.set_page_config(page_title="AirSentinel — Delhi", layout="wide", page_icon="🛰")
    st.markdown(_CSS, unsafe_allow_html=True)
    _header()

    _scoreboard()

    # 2) Forecast grid map
    _section("2 · Hyperlocal forecast grid (1 km)")
    layer2 = _load_json(LAYER2_JSON)
    if layer2 is None:
        st.info("Run `python scripts/build_layer2.py` to generate `outputs/layer2_sample.json`.")
    elif pdk is None:
        st.info("pip install pydeck to render the map.")
    else:
        if layer2.get("is_simulated_replay"):
            st.markdown(f'<div class="as-note">Replayed snapshot — forecasts issued at '
                        f'<b>{layer2["generated_for_datetime"]}</b> (historical replay, not a live '
                        "feed).</div>", unsafe_allow_html=True)
        horizons = sorted({c["horizon_h"] for c in layer2["cells"]})
        # default to the LONGEST horizon — the anticipatory edge the project foregrounds
        h = st.radio("Forecast horizon", horizons, index=len(horizons) - 1,
                     format_func=lambda x: f"{x}h", horizontal=True)
        render_grid_map(layer2, h)
        # calibrated probability of a Severe episode (split-conformal) — grid share above 50%
        exc = [c.get("exceedance_prob_250") for c in layer2["cells"]
               if c["horizon_h"] == h and c.get("exceedance_prob_250") is not None]
        if exc:
            import numpy as _np
            share = float(_np.mean([e > 0.5 for e in exc]))
            st.markdown(f'<div class="as-note">Calibrated <b>P(Severe &gt;250)</b> at {h}h — city '
                        f'mean <b>{_np.mean(exc)*100:.0f}%</b>; <b>{share*100:.0f}%</b> of the grid '
                        "is more-likely-than-not to breach Severe. Split-conformal on out-of-sample "
                        "residuals from the test window <i>preceding</i> this replay time (~1 month "
                        "here) — honest but short; tail probabilities are approximate. Hover a cell "
                        "for its probability + 90% interval.</div>",
                        unsafe_allow_html=True)
        st.markdown('<div class="as-note">CPCB AQI bands: Good · Satisfactory · Moderate · Poor · '
                    "Very Poor · Severe (green → maroon). Shade deepens with PM2.5.</div>",
                    unsafe_allow_html=True)

    if layer2 is not None:
        _attribution(layer2)
        _impact(layer2)
    _agent()

    st.markdown(
        '<div class="as-footer">AirSentinel · ET AI Hackathon PS5 · '
        "historical replay, not a live feed</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
