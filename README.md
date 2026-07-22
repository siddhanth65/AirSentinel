# AirSentinel — AI-Powered Urban Air Quality Intelligence

**ET AI Hackathon 2.0 · Phase 2 · Problem Statement #5** — anticipatory air quality
intelligence for smart-city intervention. *From reactive monitoring to anticipatory
intervention.*

AirSentinel forecasts hyperlocal air quality **24–72 hours ahead** across Delhi's CPCB
stations using a spatiotemporal graph neural network, attributes each forecast pollution
spike to its likely source (meteorology vs. biomass burning vs. traffic/industry) via
gradient-based feature attribution over the model inputs (VIIRS fire + station NO₂/CO/SO₂ +
ERA5 meteo), and drives an **agentic layer** that turns the forecast into a ranked
enforcement action list and multilingual (English/Hindi/Tamil/Bengali/Punjabi) citizen
advisories — every number traceable to the model output.

> **Why this vs what Delhi already has:** Delhi's official IITM forecast system predicted
> **5 of 14 severe days** in winter 2024-25, and GRAP enforcement was triggered on
> *observed*, not forecast, AQI (CEEW audit, Oct 2025). AirSentinel targets exactly those
> two documented gaps: severe-episode anticipation and a public, auditable forecast→action
> loop. Full honest comparison (incl. what we do *not* claim): [docs/POSITIONING.md](docs/POSITIONING.md).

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
persistence baseline. **All models are scored on one shared support mask** (rows where every
forecaster has a value), so the comparison is apples-to-apples. Reproduce with
`scripts/run_baselines.py` → `scripts/train.py` → `scripts/rescore.py`.

**Full test window (Oct 2019 – Jul 2020):**

| model       | rmse_24h | rmse_48h | rmse_72h | impr_24h | impr_48h | impr_72h |
|-------------|---------:|---------:|---------:|---------:|---------:|---------:|
| persistence |    79.85 |    95.73 |   106.74 |     —    |     —    |     —    |
| arima       |    93.72 |   104.25 |   106.87 |  −17.4%  |   −8.9%  |   −0.1%  |
| dlinear     |    74.50 |    86.25 |    92.19 |  +6.7%   |  +9.9%   |  +13.6%  |
| **stgnn**   | **75.25**| **86.24**| **91.20**| **+5.8%**|**+9.9%** |**+14.6%**|

**Read this table honestly.** On *flat full-test average* RMSE the ST-GNN and a strong linear
baseline — **DLinear** (decomposition + linear, AAAI'23) — are a **wash** (DLinear edges 24h,
tie at 48h, ST-GNN wins 72h). The full window is diluted by a clean-air, out-of-distribution
COVID-lockdown tail where forecasting adds little. The ST-GNN earns its place on the two things
that actually matter for intervention, where it is *not* a wash:

**High-pollution winter (Oct 2019 – Feb 2020, the project's focus season):**

| horizon | persistence | stgnn | improvement |
|---------|------------:|------:|------------:|
| 24h     |       99.54 | 91.41 |       +8.2% |
| 48h     |      120.17 |103.86 |      +13.6% |
| 72h     |      134.45 |110.62 |  **+17.7%** |

In the winter focus season the ST-GNN pulls clearly ahead (**+17.7% at 72h**). A controlled
ablation isolates each ingredient: **ERA5 meteorology** roughly doubled the station-only gain
(see [`outputs/benchmarks/meteo_ablation.md`](outputs/benchmarks/meteo_ablation.md)). **VIIRS
fire** is kept for *attribution*, not accuracy — it is overall-neutral-to-slightly-negative on
the forecast and is fed **lagged by one day** so no same-day satellite pass leaks into a
forecast (a leak we found and closed; see below). **ARIMA** is a proper horizon-resolved h-step
forecaster here (it genuinely can't beat persistence short-horizon — realistic, not a strawman).
Full per-regime breakdown incl. the COVID tail:
[`outputs/benchmarks/regime_breakdown.md`](outputs/benchmarks/regime_breakdown.md).

**Attribution is validated, not just asserted.** Our gradient-based biomass share (~14-16% on
the 2019-11-03 peak snapshot) sits inside the published Delhi range — essentially the same as
the rigorous 2025 chemical-transport estimate (~14%) and within the 31±16% measurement band,
well short of over-claiming the >40% peak-day figure. Full comparison vs SAFAR / IIT-Kanpur /
Frontiers-2019 / npj-2025, with the method caveats, is in
[docs/ATTRIBUTION_VALIDATION.md](docs/ATTRIBUTION_VALIDATION.md). Each cell also carries an
**MC-dropout confidence** score.

We also report a **seasonal-naive** (weekly) baseline for completeness; for Delhi PM2.5 it
is far weaker than persistence (RMSE ≈ 119 vs 80 at 24h), so **persistence remains the
baseline to beat** and the headline improvements are computed against it.

> **Where it counts most — the severe-pollution episodes (the clearest win).** On the
> highest-pollution hours (observed PM2.5 > 250 µg/m³ — India's "Severe" band, ~23k test hours),
> both persistence *and* DLinear fail (they smooth the peaks): **DLinear loses to persistence by
> −6.3% / −7.1% at 48/72h.** Our **tail-weighted loss (β=0.5)** makes the ST-GNN the **only model
> that beats persistence on the severe hours at every horizon** — **+3.3% / +7.0% / +7.8%** RMSE
> at 24/48/72h (shared-mask; see `regime_breakdown.md`). That is a ~15-point swing over DLinear
> at 72h, exactly in the regime where enforcement and health advisories matter. The flat-average
> wash above is the price; this is what the model is *for*.

**Response time — severe-episode early warning.** Treating "forecast > 250" as an alarm, we
quantify the signal→intervention lead time ([docs/EARLY_WARNING.md](docs/EARLY_WARNING.md)).
Honest result: on overall severe-alarm F1 the ST-GNN **beats persistence at 48 h and 72 h**
(persistence is only strong on episode *continuations*). Its distinct value is **episode onsets**
— clean→severe transitions persistence is structurally blind to (onset recall 0). The ST-GNN
flags **15-23% of onsets up to 72 h ahead**, the only anticipatory signal on exactly the events a
reactive system never sees coming.

**Calibrated confidence, not just a point number.** Every grid cell carries a **split-conformal
P(PM2.5 > 250)** and a 90% prediction interval — the "Severe" alarm as a *calibrated probability*,
not a yes/no — calibrated on out-of-sample residuals from the test window *preceding* the replay
time (exactly how it would run operationally). The agent's advisory speaks in that probability
("97% chance of Severe in 72 h"). Code in `src/airsentinel/uncertainty/conformal.py`.

**Self-computed business impact.** From the forecast grid + published NCT Delhi population
(19.5 M / 1,484 km², cited), `scripts/health_impact.py` derives how many people the forecast
places in Severe air at each horizon (a head-count at t+h, deliberately *not* multiplied by
lead time) and the **person-hours of Severe exposure across the 24→72 h outlook**
(trapezoid-integrated between forecast snapshots) — figures the project *computes*, not a
generic citation ([docs/HEALTH_IMPACT.md](docs/HEALTH_IMPACT.md); uniform-density
approximation, WorldPop upgrade path noted).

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
python scripts/train.py             # train ST-GNN (+ ERA5 meteo); needs a GPU (4GB is enough)
python scripts/rescore.py           # CANONICAL benchmark: shared-mask table + regime breakdown
                                    #   -> regenerates the exact numbers quoted above
python scripts/early_warning.py     # severe-episode onset early-warning report
python scripts/health_impact.py     # self-computed Severe-exposure figures
python scripts/build_layer2.py      # Layer 2: forecast -> 1km grid -> outputs/layer2_sample.json
python scripts/run_agent.py         # Layer 3: enforcement + EN/HI/TA/BN/PA advisory (free Groq key)
# optional: scripts/ablation_meteo.py (ERA5 contribution), scripts/diagnose.py (legacy slicing)
```

> Note: `run_baselines.py --synthetic` (smoke test) overwrites the tracked benchmark table;
> restore the real one afterwards with `git checkout -- outputs/benchmarks/`.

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
- **Week 2 ✅** — ST-GNN (residual + learnable persistence gate) with ERA5 meteo + VIIRS-fire
  fusion and a **tail-weighted loss**. Beats persistence at every horizon (winter **+14.9% at
  72h**) and, uniquely, on the severe >250 µg/m³ episodes (+3.6% at 72h).
- **Week 3 ✅** — 1km IDW grid, Layer 2 JSON contract (`build_layer2.py` →
  `outputs/layer2_sample.json`, AQI-labelled, per-cell × 24/48/72h), pydeck map, and
  **gradient-based source attribution** (meteorology / biomass-fire / traffic-industry) with
  **MC-dropout confidence**. Biomass = VIIRS fire (NASA FIRMS, no GEE), traffic = station
  NO₂/CO/SO₂. Computed, never fabricated (Hard Constraint #3), and **validated** vs published
  apportionment ([docs/ATTRIBUTION_VALIDATION.md](docs/ATTRIBUTION_VALIDATION.md)).
- **Week 4 🔄** — Layer 3 agent ✅: deterministic enforcement ranking + LLM-phrased
  recommendations + multilingual (EN/HI/TA/BN/PA) citizen advisory with script-validation
  (garbled translations are rejected, never shipped), reading **only** the Layer-2 JSON
  (every number traceable — Hard Constraint #3). Default LLM is **Groq** (free key,
  console.groq.com); Anthropic is opt-in. `scripts/run_agent.py` → `outputs/agent_output.json`
  (the output file contains no keys).
- **Submission package ✅** — 10-section document
  ([docs/SUBMISSION_DOCUMENT.md](docs/SUBMISSION_DOCUMENT.md)), positioning vs Delhi's
  official SAFAR/DSS system ([docs/POSITIONING.md](docs/POSITIONING.md)), demo video
  (3:28, built reproducibly by `scripts/make_demo_video.py` → `outputs/demo/` — TTS
  narration + real dashboard captures; script/narration in
  [docs/DEMO_VIDEO_SCRIPT.md](docs/DEMO_VIDEO_SCRIPT.md)), MIT LICENSE.

## License

[MIT](LICENSE).
