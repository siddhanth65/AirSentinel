# AirSentinel — AI-Powered Urban Air Quality Intelligence

**ET AI Hackathon 2.0 · Phase 2 · Problem Statement #5** — anticipatory air quality
intelligence for smart-city intervention. *From reactive monitoring to anticipatory
intervention.*

AirSentinel forecasts hyperlocal air quality **24–72 hours ahead** across Delhi's CPCB
stations using a spatiotemporal graph neural network, attributes each forecast pollution
spike to its likely source (meteorology vs. biomass burning vs. traffic/industry) via
gradient-based feature attribution over the model inputs (VIIRS fire + station NO₂/CO/SO₂ +
ERA5 meteo), and drives an **agentic layer** that turns the forecast into a ranked
enforcement action list and bilingual (English/Hindi) citizen advisories — every number
traceable to the model output.

> **The execution contract for this repo is [CLAUDE.md](CLAUDE.md).** Read it before
> building anything. The single rule that matters most: **baselines and the eval harness
> come before any model, and no borrowed/published number is ever reported as ours.**

---

## Architecture

```
CPCB/OpenAQ history ─┐
ERA5 meteorology ─────┼─→ [Layer 1: ST-GNN] ─→ per-station forecast (24/48/72h)
Sentinel-5P / MODIS ──┘         │
                                 ↓ (benchmarked against persistence + ARIMA)
                        [Layer 2: grid interpolation + SHAP attribution]
                                 │
                                 ↓ (structured JSON: forecast + attribution per cell/time)
                        [Layer 3: LLM agent — enforcement ranking + advisories]
                                 │
                                 ↓
                        [Dashboard: map + scoreboard + agent output]
```

---

## Benchmark table (the centerpiece)

Real Delhi CPCB data (38 stations, 2015-2020), strict **temporal** split (train → 2019-09-30,
test 2019-10-01 → 2020-07-01), PM2.5 RMSE in µg/m³. Improvement = RMSE reduction vs the
persistence baseline. Reproduce with `scripts/run_baselines.py` then `scripts/train.py`.

**Full test window (Oct 2019 – Jul 2020):**

| model       | rmse_24h | rmse_48h | rmse_72h | impr_24h | impr_48h | impr_72h |
|-------------|---------:|---------:|---------:|---------:|---------:|---------:|
| persistence |    79.56 |    95.30 |   106.34 |     —    |     —    |     —    |
| arima       |   110.93 |   110.93 |   110.93 |  −39.4%  |  −16.4%  |   −4.3%  |
| **stgnn**   | **72.21**| **83.07**| **87.67**| **+9.2%**|**+12.8%**|**+17.6%**|

(ST-GNN includes ERA5 meteo + VIIRS-fire fusion. Adding the fire feature is ~neutral on
overall RMSE — marginally better at the decision-relevant 48h/72h, marginally worse at 24h
where persistence dominates — its main role is enabling biomass source attribution.)

**High-pollution winter (Oct 2019 – Feb 2020, the project's focus season):**

| horizon | persistence | stgnn | improvement |
|---------|------------:|------:|------------:|
| 24h     |       99.57 | 90.25 |       +9.4% |
| 48h     |      120.15 |104.06 |      +13.4% |
| 72h     |      134.51 |109.44 |  **+18.6%** |

The ST-GNN beats persistence and ARIMA at **every horizon**, with the largest edge at the
hardest, most decision-relevant 72h range. Adding **ERA5 meteorology** lifts the gain at
every horizon on top of a station-only model (+7.7%→+11.2% at 24h, +14.3%→+17.4% at 72h —
see [`outputs/benchmarks/meteo_ablation.md`](outputs/benchmarks/meteo_ablation.md)); the
per-regime breakdown incl. the out-of-distribution COVID lockdown is in
[`outputs/benchmarks/regime_breakdown.md`](outputs/benchmarks/regime_breakdown.md).

**Satellite fusion (VIIRS fire):** adding the regional active-fire feature is ~neutral on
overall RMSE (meteo-only +11.2/+12.7/+17.4 → +fire +9.2/+12.8/+17.6 at 24/48/72h) and, as
noted below, slightly *worsens* severe-hour skill. We keep it because it powers genuine
**biomass source attribution** (below) — an honestly-reported ablation, not a free win.

We also report a **seasonal-naive** (weekly) baseline for completeness; for Delhi PM2.5 it
is far weaker than persistence (RMSE ≈ 119 vs 80 at 24h), so **persistence remains the
baseline to beat** and the headline improvements are computed against it.

> **Where the model does *not* yet win (stated plainly).** On the highest-pollution hours
> (observed PM2.5 > 250 µg/m³ — India's "Severe" band, ~23k test hours), the ST-GNN
> *underperforms* persistence (−4.2% / −11.5% / −5.2% RMSE at 24/48/72h; see
> `regime_breakdown.md`). The overall gains above come from calm-to-moderate hours, not the
> extreme peaks — a peak-smoothing effect of the MSE loss that the **VIIRS-fire fusion makes
> slightly worse** (it lowers mean MSE while smoothing peaks more). This is the central
> motivation for a **tail-weighted loss**, the top item in
> [docs/MODEL_ROADMAP.md](docs/MODEL_ROADMAP.md) — the metric to watch is episode RMSE.

> Honesty note: the prototype demo replays **historical** data as if live. It is not a
> live feed. The COVID-lockdown tail of the test set is out-of-distribution and reported
> separately, not hidden. See [CLAUDE.md](CLAUDE.md) §9/§11.

---

## Quickstart

```bash
# 1. environment
python -m venv .venv && . .venv/Scripts/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. smoke-test the whole pipeline on SYNTHETIC data (no API keys needed)
python scripts/run_baselines.py --synthetic
#    -> prints a scoreboard and writes outputs/benchmarks/benchmark_table.{csv,md}
#    (synthetic numbers are NOT reportable — they only prove the harness runs)

# 3. run the tests
pytest -q

# 4. launch the dashboard
python scripts/run_dashboard.py
```

To reproduce the **real** benchmark (Week 1–2):

```bash
cp .env.example .env          # add KAGGLE_API_TOKEN (CPCB mirror download)
python scripts/run_baselines.py     # lock persistence + ARIMA on real Delhi data
python scripts/train.py             # train ST-GNN (+ ERA5 meteo), re-score vs baselines
python scripts/diagnose.py          # per-regime breakdown (winter / COVID)
python scripts/ablation_meteo.py    # measure the ERA5-meteo contribution
python scripts/build_layer2.py      # Layer 2: forecast -> 1km grid -> outputs/layer2_sample.json
python scripts/run_agent.py         # Layer 3: enforcement ranking + EN/HI advisory (Groq, free)
```

ERA5 meteorology is fetched automatically from the **Open-Meteo Historical API**
(ERA5 reanalysis, free, no API key) and cached under `data/raw/meteo/`.

---

## Required credentials

| Service | Var / setup | Used for | Get it |
|---|---|---|---|
| Kaggle | `KAGGLE_API_TOKEN` in `.env` | CPCB historical mirror (2015-2020) | https://www.kaggle.com/settings |
| Open-Meteo | none (keyless) | ERA5 meteorology | https://open-meteo.com/en/docs/historical-weather-api |
| OpenAQ | `OPENAQ_API_KEY` in `.env` | live/recent station data (demo) | https://docs.openaq.org/ |
| NASA FIRMS | `FIRMS_MAP_KEY` in `.env` | VIIRS fire (biomass attribution) | https://firms.modaps.eosdis.nasa.gov/api/area/ |
| Groq | `GROQ_API_KEY` in `.env` | Layer 3 agent (**free**, default) | https://console.groq.com/keys |
| Anthropic | `ANTHROPIC_API_KEY` in `.env` | Layer 3 agent (opt-in; bills per token) | https://console.anthropic.com/ |
| Google Earth Engine | `earthengine authenticate` | Sentinel-5P / MODIS / VIIRS (stretch) | https://earthengine.google.com/ |

All datasets are public and non-personal. See [CLAUDE.md](CLAUDE.md) §10 for the full
data-source + license list.

---

## Repo layout

```
config/config.yaml            # all tunables (city bbox, horizons, split date, paths)
scripts/run_baselines.py      # Week 1: the baseline scoreboard (start here)
scripts/train.py              # Week 2: ST-GNN + re-benchmark
scripts/run_dashboard.py      # Streamlit command-center demo
src/airsentinel/
  data/        ingestion (openaq, era5, satellite) + clean + synthetic smoke-test
  graph/       station graph construction
  baselines/   persistence + ARIMA   <-- BUILD FIRST
  eval/        metrics + temporal-split harness
  models/      ST-GNN
  grid/        IDW interpolation to 1km grid
  attribution/ SHAP source attribution + Layer 2 JSON schema
  agent/       Layer 3: enforcement ranking + bilingual advisory
  dashboard/   Streamlit + pydeck app
tests/                        # guards the honest-benchmark rules
```

---

## Status

- **Week 1 ✅** — real CPCB Delhi data pipeline, cleaning, station graph, persistence +
  ARIMA baselines, temporal-split eval harness. Scoreboard locked.
- **Week 2 ✅** — ST-GNN (residual + learnable persistence gate) with ERA5 meteo fusion.
  Beats persistence at every horizon; **+19.2% RMSE at 72h** in the winter focus window.
- **Week 3 🔄** — 1km IDW grid interpolation ✅, Layer 2 JSON contract
  (`scripts/build_layer2.py` → `outputs/layer2_sample.json`, CPCB-AQI-labelled, per-cell ×
  24/48/72h) ✅, pydeck forecast-grid map ✅, **gradient-based source attribution**
  (meteorology / biomass-fire / traffic-industry, per station → nearest grid cell) ✅.
  Traffic = station NO₂/CO/SO₂ (already features); biomass = **VIIRS active fire via NASA
  FIRMS** (free `MAP_KEY`, no GEE) — wired end-to-end; the biomass bucket activates once the
  model is **retrained with `model.use_satellite_features: true`** (needs `FIRMS_MAP_KEY`).
  Attribution is computed (gradient×input saliency), never fabricated (Hard Constraint #3).
- **Week 4 🔄** — Layer 3 agent ✅: deterministic enforcement ranking + LLM-phrased
  recommendations + bilingual (EN/Hindi) citizen advisory, reading **only** the Layer-2 JSON
  (every number traceable — Hard Constraint #3). Default LLM is **Groq (free)**; Anthropic is
  opt-in. `scripts/run_agent.py` → `outputs/agent_output.json` (key-free). Remaining: demo
  video, 10-section document, LICENSE.

## License

TBD before submission (add an OSI license, e.g. MIT).
