# CLAUDE.md — AirSentinel: AI-Powered Urban Air Quality Intelligence
**Project for: ET AI Hackathon 2.0 — Phase 2 (Build Sprint / Prototype Submission)**
**Problem Statement: #5 — AI-Powered Urban Air Quality Intelligence for Smart City Intervention**
**Builder: Sid (solo) — final-year B.Tech CSE, IIIT Delhi**
**Submission deadline: Wednesday, 22 July 2026, 11:59 PM IST**
**Deliverables required: Detailed Document, 3–4 min Demo Video, GitHub URL, additional files**

---

## 0. Read this first — how to use this file

This is the execution contract for the whole build. Claude Code (or any agent working this repo)
should treat every section below as binding unless Sid explicitly overrides it in conversation.
When in doubt: **ship the quantitative core before any polish.** The single most important artifact
in this entire project is the benchmark table showing the model beats persistence/ARIMA baselines
by a clear, honestly-computed margin. Everything else — satellite fusion, the agent layer, the
map UI — is in service of making that core result legible and impressive. Do not let any of those
secondary layers consume time at the expense of the core forecasting pipeline and its evaluation
harness.

If a task is ambiguous, prefer: (1) the option that produces a measurable number over the option
that produces a nicer demo, (2) the option that ships something working today over the option that
is architecturally cleaner but slower, (3) the option that is honest about its baseline over the
option that looks better on a slide.

---

## 1. Project identity

- **Name:** AirSentinel (placeholder — Sid may rename; update this file and the README if so)
- **Tagline:** "From reactive monitoring to anticipatory intervention."
- **One-line pitch:** A spatiotemporal AI system that forecasts hyperlocal air quality 24–72 hours
  ahead, attributes pollution spikes to their likely source, and drives an agentic layer that turns
  the forecast into ranked enforcement actions and multilingual citizen advisories — all benchmarked
  against naive baselines with a published, reproducible accuracy gain.
- **City scope for the prototype: Delhi only.** Do not add a second city until the Delhi pipeline
  is fully working end-to-end (data → forecast → grid → attribution → agent → demo). This is the
  single highest-leverage scope-discipline rule in this project.
- **Time horizon focus: 48h and 72h forecasts**, not just 24h. Persistence is nearly unbeatable at
  very short horizons; the model's edge becomes visible and defensible at 48–72h. Report all three
  horizons (24h/48h/72h) but foreground 48h/72h in the headline numbers.
- **Season/window focus:** prioritize Delhi's high-pollution window (roughly October–January) for
  training/eval emphasis, since that's where forecast accuracy matters most and where the model's
  edge over persistence is most visible and most defensible to judges.

---

## 2. Hard constraints (do not violate)

1. **Never fabricate or borrow a benchmark number as if it were ours.** Every "we beat baseline X by
   Y%" claim in the document, deck, or video MUST be computed on our own Delhi data with our own
   evaluation harness. Published numbers from SOCAIRE, AirFormer, E-STGCN, etc. may be cited as
   *precedent* ("prior work on similar tasks reports gains of this order") but never substituted for
   our own measured result.
2. **Persistence and ARIMA baselines must be implemented and locked BEFORE any neural network code
   is written.** This is not optional and not reorderable. See Section 6, Week 1.
3. **The LLM/agent layer must never invent a number.** It only reads, ranks, translates, and phrases
   outputs that the quantitative model already produced. If the agent's output references a
   percentage, a zone name, or a contribution figure, that figure must be traceable to a field in
   the model's structured output JSON. No exceptions — this is what separates a real intelligence
   layer from an LLM wrapper, and judges in this rubric explicitly reward auditability.
4. **No claims about regulatory/legal compliance coverage we haven't actually implemented.** If we
   reference OISD/Factory Act/CPCB regulations in the document, we cite the real public regulation,
   we do not claim AI-driven legal compliance checking unless we actually built it.
5. **All data sources must be real and publicly accessible** (CPCB/OpenAQ, Sentinel-5P/MODIS via
   Google Earth Engine, ERA5/IMD, OpenStreetMap, VIIRS fire data). No synthetic/mocked data may be
   presented as real in the demo or document. If something is simulated (e.g. "live" data replay
   from historical records), the document and video must say so plainly.
6. **Reproducibility is a deliverable.** The GitHub repo must let a judge clone, install
   requirements, and reproduce the benchmark table with one or two commands. This is graded under
   Technical Excellence and is also just good practice for the document's "reproducibility" section.

---

## 3. Why this problem statement (context for any agent picking up this repo)

This project was selected after an explicit comparative research pass across all 8 ET AI Hackathon
problem statements, using a solo-buildability lens: availability of real public data, presence of a
defensible quantitative baseline to beat, demo visual impact, and fit to the builder's existing
skills (CV pipelines, graph ML, time-series, XAI/SHAP, geospatial transforms).

PS5 (Air Quality) ranked #1 because:
- It has the richest fully-public, fully-free data stack of any of the 8 statements: CPCB CAAQMS
  station data (via OpenAQ's documented REST API, with CPCB's own portal as a cross-check), Sentinel-5P
  TROPOMI NO2/aerosol index and MODIS AOD (both one call away in Google Earth Engine), ERA5/IMD
  meteorology, OpenStreetMap land-use, and VIIRS/MODIS fire-pixel data for stubble-burning
  attribution.
- It has a crisp, internationally-published baseline-beating pattern to follow: short-horizon AQI/PM2.5
  forecasting has a well-studied "persistence" baseline (tomorrow = today) that strong spatiotemporal
  models reliably beat by a large, citable margin (SOCAIRE reports ~60% RMSE improvement over
  persistence; AirFormer reports 5–8% MAE gains over the best prior deep baseline at 24–72h; an
  India-specific precedent — E-STGCN on 37 Delhi CPCB stations — reports ~10–22% gains over strong/
  classical baselines on daily horizons). These are cited as precedent only — see Hard Constraint #1.
- The demo is inherently visual: a live, color-coded, zoomable forecast map of a real city is exactly
  the "command-center" aesthetic that makes judges sit up in a 3–4 minute video.
- It maps directly onto the builder's existing technical strengths: spatiotemporal graph neural
  networks (graph ML), time-series forecasting, SHAP-based attribution (XAI), and geospatial
  coordinate handling (familiar from prior CV/homography work).
- The business case is large and easy to quantify for the "Business Impact" rubric dimension: India's
  air pollution burden is independently estimated at roughly 1.7+ million deaths/year and ~9.5% of
  GDP in economic loss (Lancet Countdown, 2025) — cite this, verify the exact figure/year against the
  source before presenting it, and always attribute it.
- The other 7 statements were deprioritized specifically because they lack a clean public
  ground-truth baseline a solo builder can measure against in 4 weeks (energy supply chain
  resilience, data-centre EPC, industrial knowledge brain), or are more scope-sprawling for one
  person despite good data (counterfeit/fraud, cyber UEBA), or have a real but narrower
  baseline (battery RUL, industrial safety/TEP). Do not re-litigate this decision mid-build; if a
  pivot is needed, the fallback is PS7 (cyber UEBA on CERT/CIC-IDS2017/UNSW-NB15), which has the most
  turnkey benchmarks.

---

## 4. System architecture

Three layers. Build and validate them strictly in this order — do not start Layer 2 until Layer 1's
benchmark table is locked, and do not start Layer 3 until Layer 2 is producing real attributed grid
output.

### Layer 1 — Forecasting core (the thing that wins Technical Excellence)
- **Input:** historical CPCB station readings (PM2.5, PM10, NO2, SO2, CO, O3) for Delhi, plus ERA5
  meteorology (wind speed/direction, temperature, relative humidity, boundary layer height) as
  exogenous features.
- **Graph construction:** nodes = CPCB stations; edges = inverse-distance and/or wind-direction-
  weighted connections between stations (a station downwind of another should have a stronger edge
  on high-wind days — start simple with pure distance-based edges, add wind-weighting only if time
  permits).
- **Model:** spatiotemporal graph neural network — STGCN-style (graph convolution for spatial
  structure + temporal convolution or GRU for the time axis), implemented in PyTorch Geometric.
  Graph WaveNet is an acceptable alternative if STGCN proves awkward to fit to irregular station
  spacing.
- **Targets:** PM2.5 (primary) and overall AQI (secondary), forecast at 24h / 48h / 72h horizons.
- **Baselines (mandatory, built first):**
  - *Persistence:* forecast(t+h) = observed(t).
  - *ARIMA:* per-station univariate ARIMA, standard order search (or fixed reasonable order if time
    is short — document the choice).
- **Evaluation harness:** RMSE and MAE per horizon, computed identically for baselines and model, on
  a held-out temporal split (never a random split — air quality is autocorrelated in time, a random
  split leaks information and will produce dishonest results that an informed judge could call out).
- **Satellite fusion (secondary, only after the core forecaster is solid):** add Sentinel-5P TROPOMI
  NO2 and MODIS AOD as additional exogenous features via the Google Earth Engine Python API. This is
  the "innovation" differentiator on top of a working core — do not attempt it before the core
  works.

### Layer 2 — Spatial grid + source attribution
- **Grid interpolation:** take per-station forecasts and interpolate to a 1km grid over Delhi using
  inverse-distance weighting (IDW) as the simple/robust default; a small learned interpolation head
  is a stretch goal only.
- **Source overlay data:** VIIRS/MODIS active-fire pixel data (stubble-burning signal, strongest
  Oct–Nov), TROPOMI NO2 plume data (traffic/industry signal).
- **Attribution method:** SHAP on the trained GNN's exogenous features, computed per-zone per-
  timestep, to produce a human-readable breakdown like "this forecast spike in Zone X is
  approximately A% meteorology-driven, B% fire/biomass-driven, C% traffic/industry-driven." This
  must be derived from the actual SHAP values, not hand-authored.
- **Output format:** a structured JSON per grid-cell per timestep containing the forecast value, the
  attribution breakdown, and the confidence/uncertainty if available. This JSON is the single
  interface between Layer 2 and Layer 3 — the agent in Layer 3 must only read from this structure,
  never invent equivalent numbers itself (see Hard Constraint #3).

### Layer 3 — Agentic action layer
- **Input:** the Layer 2 structured JSON (forecast + attribution per zone/timestep).
- **Agent responsibilities (via Claude API):**
  1. **Enforcement prioritization:** rank zones/sources by predicted contribution to forecast
     pollution, output a ranked list of recommended actions (e.g., "Zone Y: elevated NO2
     contribution, recommend inspection of construction/industrial activity in this zone") —
     phrased from the real attribution numbers, with the number always shown alongside the
     recommendation.
  2. **Citizen health advisory generation:** plain-language, ward/zone-level health advisories in
     English and Hindi (extend to other languages only if there's spare time), referencing the
     actual forecast AQI category and the standard health guidance tier for that category.
  3. **Citations:** every agent output must show which underlying numbers/zones it is based on — this
     directly satisfies the rubric's emphasis on auditability.
- **What the agent must NOT do:** invent pollution sources not present in the attribution data,
  promise legal/regulatory outcomes, or generate numbers not traceable to Layer 2's JSON output.

### Data flow summary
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

## 5. Tech stack

- **Language:** Python 3.11+
- **ML/graph:** PyTorch, PyTorch Geometric (STGCN/Graph WaveNet-style model), `statsmodels` (ARIMA
  baseline), `shap` (attribution)
- **Geospatial data:** Google Earth Engine Python API (`earthengine-api`) for Sentinel-5P/MODIS/
  VIIRS; `geopandas`/`shapely` for grid and zone geometry; OpenStreetMap via `osmnx` if land-use
  features are added
- **Weather:** Copernicus Climate Data Store API (`cdsapi`) for ERA5, or IMD data if more directly
  accessible
- **Station data:** OpenAQ REST API as primary route (documented, clean); CPCB CAAQMS portal
  (app.cpcbccr.com) as a cross-check/backup source
- **Backend:** FastAPI serving model inference + agent orchestration
- **Frontend/dashboard:** Streamlit + pydeck (fastest path to a good-looking map) — upgrade to a
  React + Mapbox GL frontend only if time remains after the core is done and polish is the
  bottleneck, not before
- **LLM agent:** Claude API (Anthropic). Default model id: `claude-opus-4-8` for the agent reasoning,
  with a faster model for cheap formatting passes if needed. Verify the current model id against the
  `/claude-api` reference before hardcoding.
- **Everything must run on a laptop or a single Colab/cloud GPU session** — no production
  infrastructure, no Kubernetes, no microservices. This is a hackathon prototype; lean and reliable
  beats architecturally elaborate.

---

## 6. Build plan — 4 weeks, day-level discipline

### Week 1 — Data pipeline + baseline harness (the most important week)
- [ ] Pull CPCB/OpenAQ historical station data for Delhi (target: at least 1–2 full pollution
      seasons of history, ideally including an Oct–Jan window)
- [ ] Pull ERA5 meteorology for matching time range and station locations
- [ ] Clean data: handle CPCB negative values, placeholder/sentinel codes (e.g. 999), missing
      timestamps; document the cleaning rules in the repo
- [ ] Build the station graph (distance-based edges as the default)
- [ ] Implement the persistence baseline
- [ ] Implement the ARIMA baseline
- [ ] Build the evaluation harness: RMSE/MAE at 24h/48h/72h on a **temporal** train/test split
- [ ] **Checkpoint: have a baseline scoreboard with real numbers before moving to Week 2.** If this
      slips, everything downstream slips — protect this week above all else.

### Week 2 — The model
- [ ] Implement the spatiotemporal GNN (STGCN-style) in PyTorch Geometric
- [ ] Train on Delhi station history; tune until it reliably beats both baselines
- [ ] Lock the comparative benchmark table (persistence vs ARIMA vs model, all three horizons,
      RMSE + MAE) — this table is the centerpiece of the document and the video
- [ ] Add Sentinel-5P NO2 and MODIS AOD as exogenous features via Earth Engine; re-run the
      benchmark to show the satellite fusion's incremental contribution (this is a strong,
      specific "innovation" talking point: "adding satellite NO2 improved 72h RMSE by X% on top of
      the station-only model")
- [ ] If time is tight, satellite fusion is the first thing to cut — the station-only model beating
      baselines is already a complete, defensible core

### Week 3 — Spatial grid + attribution + dashboard
- [ ] Interpolate station forecasts to a 1km grid over Delhi (IDW)
- [ ] Pull VIIRS/MODIS fire-pixel data and TROPOMI NO2 plume layers for the same time window
- [ ] Run SHAP on the trained model to produce per-zone attribution breakdowns
- [ ] Define the Layer 2 → Layer 3 structured JSON schema and implement it
- [ ] Build the map dashboard: forecast grid, color-coded AQI, click-to-see-attribution, the
      benchmark scoreboard visible somewhere on screen

### Week 4 — Agent layer, polish, submission package
- [ ] Build the Claude-API agent: enforcement ranking + bilingual (English/Hindi) citizen advisory,
      strictly reading from the Layer 2 JSON (Hard Constraint #3)
- [ ] Add citation/traceability display in the dashboard so judges can see the agent's output is
      grounded in real numbers
- [ ] Polish the UI pass (only after everything above works)
- [ ] Record the 3–4 minute demo video (see Section 8 for the shot list)
- [ ] Write the detailed document (see Section 9 for required structure)
- [ ] Clean the GitHub repo: README, requirements.txt/pyproject, one-command reproduction path,
      LICENSE, clear folder structure
- [ ] Do a full dry run of: clone repo → install → reproduce benchmark table, exactly as a judge
      would, before submitting

---

## 7. Evaluation metrics (what we report, and how)

- **Primary:** RMSE and MAE for PM2.5 forecast at 24h/48h/72h horizons — persistence vs ARIMA vs our
  model, on a temporal (not random) held-out split.
- **Secondary:** % improvement over persistence at each horizon (the single number most likely to
  appear on a judge's notes).
- **Satellite ablation:** benchmark with vs without satellite features, to show the incremental
  contribution is real and measured, not just bolted on for narrative.
- **Attribution sanity-check:** spot-check a handful of known high-pollution events (e.g. a known
  stubble-burning spike day) and confirm SHAP attribution assigns meaningful weight to the fire
  signal on those days — this is a qualitative validation, state it as such, don't overclaim
  statistical rigor here.
- **Business impact framing:** cite India's air pollution mortality/economic burden from a real,
  attributed, verified source (Lancet Countdown or equivalent) — verify the exact figure and
  publication year before it goes in the document or video; do not reuse a remembered number without
  checking it against the live source first.

---

## 8. Demo video shot list (3–4 minutes)

1. **0:00–0:10** — Open on the live multi-zone map of Delhi, zoom into the 1km forecast grid,
   color-coded by predicted AQI. No narration needed yet beyond a one-line problem statement.
2. **0:10–0:30** — Cut to the benchmark scoreboard: "Persistence RMSE → Our model: −X% at 72h."
   This is the single most important 20 seconds in the video — it is the Technical Excellence
   proof point. Make the numbers large and legible.
3. **0:30–1:00** — Click into a high-pollution zone, show the SHAP-based source attribution
   breakdown (e.g. "62% traffic/industry, 28% biomass burning, 10% meteorology").
4. **1:00–1:40** — Show the agent firing: a ranked enforcement recommendation tied to the
   attribution numbers, then the Hindi-language citizen advisory for the same zone.
5. **1:40–2:20** — 30–40 second architecture walkthrough (use the Section 4 data-flow diagram or a
   simplified version of it) — keep this technical but fast, judges have seen architecture diagrams
   before; the differentiator is that this one is real and working.
6. **2:20–2:50** — Business impact close: the verified India air-pollution mortality/economic figure,
   tied back to "this is the problem this system addresses at city scale."
7. **2:50–3:00 (closing)** — One sentence on scalability (the same pipeline works for any city with
   CPCB-equivalent station data) and a card with the GitHub link.

Keep narration plain-language per the rubric's "Presentation & Clarity" guidance — avoid jargon
unless immediately explained.

---

## 9. Document structure (required deliverable)

The detailed document must map explicitly to all five rubric dimensions — use them as section
headers so judges don't have to hunt for the connection:

1. **Problem & Context** — the real India air quality crisis numbers (verified, cited), why existing
   CPCB monitoring is reactive not anticipatory (ties to the brief's own framing).
2. **Innovation (25%)** — the spatiotemporal GNN + satellite fusion + agentic action layer, and why
   this combination is differentiated from a plain dashboard or a plain chatbot.
3. **Technical Excellence (20%)** — the full benchmark table (persistence/ARIMA/model ×
   24h/48h/72h), the satellite-fusion ablation, the evaluation methodology (temporal split,
   reproducibility), the SHAP attribution methodology.
4. **Business Impact (25%)** — the quantified mortality/economic burden, the cost of reactive vs.
   anticipatory enforcement, a plausible (clearly-labeled-as-estimated) deployment cost/impact
   sketch for a city the size of Delhi.
5. **Scalability (15%)** — why the architecture generalizes to other Indian cities with CPCB-style
   monitoring, and to other countries with equivalent station networks; what would need to change
   for multi-city deployment.
6. **User Experience (15%)** — the dashboard design rationale, the multilingual advisory feature,
   how a city administrator or pollution-control officer would actually use this day-to-day.
7. **Architecture** — the Section 4 diagram, expanded.
8. **Data Sources & Reproducibility** — every dataset used, its access method, its license, and the
   exact steps to reproduce the benchmark table from the GitHub repo.
9. **Limitations & Honest Caveats** — state plainly: single-city scope, SHAP attribution is
   indicative not causally proven, satellite data has its own latency/resolution limits, the
   "live" demo uses historical data replay (be explicit about this, do not imply it's a live feed
   if it isn't).
10. **Ethics & Data Privacy** — station/satellite data is public and non-personal; note any
    consideration around citizen-facing advisory features (no personal data collected).

---

## 10. README requirements (GitHub deliverable)

The repo README must include, at minimum:
- One-paragraph project description and the problem statement it addresses
- Architecture diagram (can reuse the Section 4 diagram)
- The benchmark table (this should be visible in the README itself, not buried in the document)
- Setup instructions: environment creation, dependency install, required API keys/credentials
  (Earth Engine auth, Claude API key, CDS API key) and where to obtain each
- Exact commands to reproduce: (a) the baseline scoreboard, (b) model training, (c) the dashboard
  locally
- Folder structure overview
- Data source list with links and licenses
- A note on what's demo/simulated vs. fully live, matching Section 9's honesty requirement

---

## 11. Things that are easy to get wrong — explicit warnings

- **Do not use a random train/test split for time-series data.** This leaks future information into
  training and will produce an inflated, indefensible result. Always split temporally (e.g. train
  on data up to date X, test on data after date X).
- **Do not present someone else's published benchmark percentage as our own result.** See Hard
  Constraint #1. This is the single most damaging mistake available in this project, because a
  technically literate judge who recognizes the borrowed number will discount the entire submission.
- **Do not let satellite/GEE integration block the core pipeline.** If Earth Engine auth or quota
  issues eat more than ~1 day, ship the station-only model and treat satellite fusion as a stretch
  goal, clearly labeled as such if incomplete.
- **Do not let "live" demo framing become dishonest.** If the dashboard is replaying historical
  data rather than ingesting a true live feed, the document and video must say so plainly (see
  Hard Constraint #5 and Section 9, Limitations).
- **Do not let the agent layer become decorative.** If time runs short, a simpler agent that still
  genuinely reads Layer 2's JSON and produces grounded, cited output beats an elaborate multi-agent
  system that is disconnected from the real numbers.
- **Do not skip the temporal-split sanity check on suspiciously perfect "99% accuracy" type claims**
  — if any benchmark number looks suspiciously perfect, that's usually a leakage bug, not a win.
  Investigate before celebrating.

---

## 12. Definition of done (minimum viable winning submission)

At minimum, before submission, the project must have:
1. A real, reproducible benchmark table showing the model beats persistence and ARIMA on Delhi CPCB
   data at 24h/48h/72h, computed on a temporal split.
2. A working 1km grid forecast visualization for Delhi with at least basic source attribution.
3. An agent layer that produces at least one grounded enforcement recommendation and one bilingual
   citizen advisory, both traceable to real model output.
4. A 3–4 minute video following the Section 8 shot list (or a close variant).
5. A document covering all ten sections in Section 9.
6. A clean, reproducible GitHub repo per Section 10.

Anything beyond this (multi-city support, a fancier frontend, more languages, a learned
interpolation head, wind-direction-weighted graph edges) is upside, not requirement — do not trade
core-pipeline time for these.

---

## 13. Repo map (where things live)

```
AirSentinel/
├── CLAUDE.md                  # this file — the execution contract
├── README.md                  # public-facing; holds the benchmark table
├── requirements.txt           # pinned-ish deps; install path for judges
├── .env.example               # required API keys/credentials, documented
├── .gitignore
├── config/
│   └── config.yaml            # city bbox, station list, horizons, paths, split date
├── data/
│   ├── raw/                   # untouched downloads (gitignored)
│   ├── interim/               # cleaned but not feature-engineered
│   └── processed/             # model-ready tensors/frames
├── outputs/
│   ├── benchmarks/            # benchmark_table.csv / .md — the centerpiece artifact
│   └── figures/
├── scripts/                   # one-command entry points (judges run these)
│   ├── run_baselines.py       # Week 1 deliverable: the baseline scoreboard
│   ├── train.py               # Week 2: train + eval the ST-GNN
│   └── run_dashboard.py       # launches the Streamlit dashboard
├── src/airsentinel/
│   ├── data/                  # ingestion + cleaning (OpenAQ, ERA5, GEE)
│   ├── graph/                 # station graph construction
│   ├── baselines/             # persistence + ARIMA (BUILD FIRST)
│   ├── models/                # ST-GNN
│   ├── eval/                  # metrics + harness (temporal split lives here)
│   ├── grid/                  # IDW interpolation to 1km grid
│   ├── attribution/           # SHAP source attribution → Layer 2 JSON
│   ├── agent/                 # Layer 3: enforcement ranking + advisory
│   └── dashboard/             # Streamlit + pydeck app
└── tests/
```

Start in `src/airsentinel/eval/` and `src/airsentinel/baselines/`. Nothing else matters until the
baseline scoreboard exists.
