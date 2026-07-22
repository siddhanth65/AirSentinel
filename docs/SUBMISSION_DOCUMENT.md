# AirSentinel — AI-Powered Urban Air Quality Intelligence for Smart City Intervention

**ET AI Hackathon 2.0 · Phase 2 · Problem Statement #5**
**Builder:** Sid (solo) — final-year B.Tech CSE, IIIT Delhi
**GitHub:** https://github.com/siddhanth65/AirSentinel · **Demo video:** attached to submission · **License:** MIT

> *From reactive monitoring to anticipatory intervention.* AirSentinel forecasts hyperlocal
> Delhi air quality 24–72 hours ahead with a spatiotemporal graph neural network, attributes
> each forecast spike to its likely source, and drives an agentic layer that turns the
> forecast into ranked enforcement actions and multilingual citizen advisories — every number
> computed on our own data, benchmarked against honest baselines, and traceable end to end.

This document maps section-by-section onto the five judging dimensions.

---

## 1. Problem & Context

Delhi's air is the deadliest urban air in the world, and the response to it is
**reactive**: enforcement (GRAP) escalates *after* the AQI has already breached a stage
threshold, and citizens learn about severe air *while breathing it*.

The scale, from verified, attributable sources:

- **1,718,000 deaths** in India attributable to anthropogenic PM2.5 in **2022** — up 38%
  since 2010 (*Lancet Countdown 2025*, India Data Sheet, Oct 2025).
- Economic cost **$339.4 billion ≈ 9.5% of GDP** in 2022 (same source, indicator 4.1.4).

Delhi is not unmonitored — ~40 CPCB continuous stations stream hourly data — and it is not
un-forecast: IITM Pune operates SAFAR (since 2018) and the WRF-Chem–based DSS (since 2021).
The documented problem is that the existing system **fails exactly where it matters and
doesn't reach the public**:

- The CEEW independent audit (*"How Well Can Delhi Predict Air Quality?"*, Oct 2025) found
  the official system correctly predicted only **5 of 14 severe (AQI>400) days** in winter
  2024-25, consistently underpredicting PM2.5/PM10.
- The same audit: **"All GRAP-III and GRAP-IV implementations in Delhi last winter were
  based on observed AQI levels, rather than forecasted levels."** A forecast exists;
  enforcement still acts on yesterday's air.
- The DSS's own model-description paper states it **"cannot quantitatively capture AQI>400
  (severe) conditions"** and runs on a static 2016 emissions inventory; its output goes to
  CAQM/government only — never to citizens.

AirSentinel is aimed at precisely those two documented gaps: **severe-episode
anticipation** and a **public, auditable forecast→action loop**. (Full positioning,
including what we do *not* claim, in `docs/POSITIONING.md`.)

---

## 2. Innovation (25%)

The innovation is not any single component — it is a complete, working,
**honesty-hardened** chain from raw public data to ranked action, with a measured number at
every link:

1. **Spatiotemporal GNN tuned for the tail, not the average.** A GRU + graph-convolution
   forecaster over the 38-station CPCB graph with ERA5 meteorology (including
   boundary-layer height, Delhi's key winter dispersion variable) and a **tail-weighted
   loss** selected by explicit β-sweep. Result: the **only model in our benchmark that
   beats persistence on severe (>250 µg/m³) hours at every horizon** — the exact regime
   where the official system is documented to fail, and where the strong linear baseline
   (DLinear, AAAI'23) *loses* to persistence.
2. **Onset early-warning, quantified.** Persistence-style reactive logic has onset recall
   **zero by construction** — it can never predict a clean→severe transition. AirSentinel
   flags **15–23% of severe-episode onsets up to 72h ahead**, converting 0h of reaction
   time into real lead time, and we publish the full precision/recall table rather than a
   cherry-picked hit rate.
3. **Calibrated probability, not a point guess.** Every 1 km grid cell carries a
   **split-conformal P(PM2.5 > 250)** and a 90% prediction interval, calibrated on
   out-of-sample residuals *preceding* the forecast issue time — exactly as it would run
   operationally. The citizen advisory speaks in that probability ("97% chance of Severe
   air within 72h").
4. **Source attribution that is computed and validated, never asserted.** Gradient×input
   attribution over the model's real inputs (VIIRS fire → biomass; station NO₂/CO/SO₂ →
   traffic/industry; ERA5 → meteorology), with MC-dropout confidence, and **validated
   against published Delhi source-apportionment**: our biomass share on the Nov-2019 peak
   (~14–16%) matches the rigorous 2025 chemical-transport estimate (~14%).
5. **An agent layer that cannot lie.** The LLM never computes or invents a number. Zone
   ranking is deterministic Python over the Layer-2 JSON; the LLM only phrases and
   translates. Advisories ship in **five languages** (English, Hindi, Tamil, Bengali,
   Punjabi) with **script-validation** — a translation containing foreign-script glyphs or
   a dropped number is rejected and retried, never shipped. Every figure in every language
   traces to a field in the JSON.

What makes this combination differentiated from a dashboard or a chatbot: each layer
consumes only the previous layer's *measured* output, and every claim in this document is
regenerable by scripts in the repo.

---

## 3. Technical Excellence (20%)

### 3.1 The benchmark (the centerpiece)

Real Delhi CPCB data (38 stations, 2015–2020, 1.09M hourly rows), **strict temporal split**
(train → 2019-09-30, test 2019-10-01 → 2020-07-01), PM2.5 RMSE in µg/m³. All models scored
on **one shared support mask** per horizon (rows where the target and every forecaster have
a value) — a true like-for-like comparison. Improvement = RMSE reduction vs persistence.

**Full test window (Oct 2019 – Jul 2020):**

| model | 24h | 48h | 72h | improvement vs persistence |
|---|---:|---:|---:|---|
| persistence | 79.85 | 95.73 | 106.74 | — |
| ARIMA (h-step) | 93.72 | 104.25 | 106.87 | −17.4 / −8.9 / −0.1% |
| seasonal-naive (weekly) | 118.85 | 118.97 | 119.13 | far weaker |
| DLinear (AAAI'23) | 74.50 | 86.25 | 92.19 | +6.7 / +9.9 / +13.6% |
| **ST-GNN (ours)** | **75.25** | **86.24** | **91.20** | **+5.8 / +9.9 / +14.6%** |

Read honestly: on the flat full-window average the ST-GNN and DLinear are a **wash**
(DLinear edges 24h, tie 48h, ST-GNN wins 72h) — the window is diluted by a clean-air,
out-of-distribution COVID-lockdown tail, reported separately below. The ST-GNN separates
where decisions live:

**Winter focus season (Oct 2019 – Feb 2020):** **+8.2 / +13.6 / +17.7%** vs persistence at
24/48/72h (RMSE 91.41 / 103.86 / 110.62 vs 99.54 / 120.17 / 134.45).

**Severe episodes (observed PM2.5 > 250 µg/m³, ~23,000 test hours):** the ST-GNN is the
**only model beating persistence at every horizon** — **+3.3 / +7.0 / +7.8%** — while
DLinear *loses* (−6.3 / −7.1% at 48/72h): a ~15-point swing at 72h in exactly the
enforcement-relevant regime.

**COVID lockdown (Mar–Jul 2020, out-of-distribution):** the ST-GNN **loses to persistence**
(−15.0 / −25.5 / −19.4%). We report this slice separately instead of hiding it in the
average — see Limitations.

### 3.2 Model

38-node station graph (k=6 nearest neighbours, inverse-distance weights) → per-node
Linear(19→128) → 2-layer GRU (hidden 128, dropout 0.2) → one GCNConv + LayerNorm →
**direct multi-horizon heads** (no recursive decoding, no error compounding) with a
**learnable per-horizon persistence gate** (initialised at exact persistence; learned
≈0.60/0.50/0.48). 19 features: 6 pollutants, 8 ERA5 meteo, VIIRS fire (lagged one day),
4 time encodings. Trains on a 4 GB laptop GPU (AMP).

### 3.3 Ablations and negative results (measured, kept in the open)

- **ERA5 meteorology** roughly doubled the station-only gain (`meteo_ablation.md`).
- **VIIRS fire** is overall-neutral for accuracy; kept because it powers biomass
  attribution. Cost disclosed.
- **Tail-loss β-sweep:** β=0.5 dominates β=1 — wins severe episodes at every horizon while
  staying competitive overall.
- **Tried and reverted, with numbers:** learned adaptive adjacency (regressed overall) and
  RevIN (regressed overall *and* wrecked the episode win). Honest negative results are in
  `docs/MODEL_ROADMAP.md` and the git history.

### 3.4 Forensic hardening

A dedicated audit pass closed every found leak/bias, each locked by a regression test
(41 tests total): VIIRS fire lagged one day (no same-day satellite pass enters a
forecast); ARIMA rebuilt as a genuine horizon-resolved h-step forecaster (not a strawman);
shared-mask scoring across all forecasters; LLM translations script-validated; the
health-exposure metric integrates exposure over the outlook rather than multiplying by
lead time.

---

## 4. Business Impact (25%)

**Self-computed impact (not a borrowed citation).** From the forecast grid and published
NCT Delhi population (19.5M / 1,484 km², uniform-density approximation, upgrade path
noted), for the Nov-2019 severe-episode replay snapshot the system places **19.5M people in
Severe air at the 72h horizon** and computes **~935M person-hours of Severe exposure over
the 24→72h outlook** (trapezoid-integrated between forecast snapshots) — quantities a
reactive monitor can only report *after the fact*, and this system flags up to three days
ahead (`scripts/health_impact.py`, `docs/HEALTH_IMPACT.md`).

**Context (cited):** 1.72M deaths and 9.5% of GDP in 2022 (Lancet Countdown 2025). Even
marginal improvements in anticipatory enforcement against a burden this size are large in
absolute terms; we deliberately do not convert exposure into avoided deaths (that requires
a concentration-response function — stated, not smuggled in).

**Unit economics of deployment.** AirSentinel is a **zero-new-hardware software layer**:
Delhi's CAAQMS stations (₹1.5–17.5 crore each to set up, ~₹1.5 crore/year to operate) are
already paid for and already streaming; the anticipation layer is what is missing. The
prototype's entire stack runs on one laptop with a 4 GB GPU and free-tier public APIs — the
marginal cost of the intelligence layer is effectively compute + one engineer.

**The gap it monetises/justifies:** CEEW documented that GRAP is triggered on observed, not
forecast, AQI. A system that gives enforcement 48–72h of lead time on severe episodes —
with a calibrated probability and a source-ranked action list — converts existing sunk
monitoring investment into anticipatory decisions. That is the pitch to a CAQM/DPCC buyer,
and it's grounded in this prototype's measured severe-episode and onset numbers.

---

## 5. Scalability (15%)

- **Any CPCB-equivalent city from one config file.** The city bbox, station list, horizons,
  split date, and thresholds all live in `config/config.yaml`; station coordinates and the
  graph are built from data, not hardcoded. The pipeline contains nothing Delhi-specific
  except configuration and the fire-belt bbox (itself a config key).
- **Data inputs scale nationally:** CPCB CAAQMS covers 500+ stations across India; ERA5
  (Open-Meteo) and VIIRS (NASA FIRMS) are global and free. OpenAQ ingestion (implemented)
  extends the same pipeline internationally to any station network OpenAQ mirrors.
- **Compute scales trivially:** one 4 GB GPU trains a city; a single mid-range server could
  retrain every metro nightly. No Kubernetes, no proprietary dependencies, MIT-licensed.
- **What multi-city deployment would actually need** (stated, not hand-waved): per-city
  station coordinate lists, a per-city fire-region bbox (or none), re-run of the β-sweep
  per pollution regime, and a WorldPop population layer for exposure. Days of work per
  city, not months.

---

## 6. User Experience (15%)

Two users, one dashboard (`scripts/run_dashboard.py`, Streamlit + pydeck command-center):

**The pollution-control officer** sees, in order: the accuracy scoreboard (including the
severe-episode and winter numbers — the "why trust this" panel), the 1 km AQI-coloured
forecast grid with per-cell calibrated P(Severe) and 90% interval on hover, the source
attribution split with confidence, the anticipatory-impact panel (people in Severe air,
person-hours, onset lead time), and the agent's ranked enforcement list — each
recommendation carrying its forecast value, probability, and dominant enforceable source.

**The citizen** gets a plain-language advisory in **five languages** (EN/HI/TA/BN/PA —
Delhi's major language communities), phrased from the CPCB health-guidance tier for the
forecast category, with the calibrated severe-probability stated. One grounded English
text, faithfully translated and script-validated — the same numbers in every language.

Honesty is part of the UX: the header and footer state plainly that the demo replays
historical data; the conformal note states its calibration window; the scoreboard shows
the diluted full-window numbers *next to* the decision-relevant ones rather than hiding
either.

---

## 7. Architecture

```
CPCB/Kaggle history (38 stations, 2015-2020) ─┐
ERA5 meteorology (Open-Meteo, keyless)  ───────┼─→ [Layer 1: ST-GNN] ─→ 24/48/72h PM2.5 per station
VIIRS fire, lagged 1 day (NASA FIRMS)  ────────┘        │  benchmarked vs persistence / ARIMA /
                                                        │  seasonal-naive / DLinear (shared mask)
                                                        ↓
                     [Layer 2: 1 km IDW grid + gradient×input attribution + MC-dropout
                      confidence + split-conformal P(Severe>250) + 90% interval]
                                                        │  structured JSON per cell × horizon
                                                        ↓
                     [Layer 3: agent — deterministic zone ranking (Python) +
                      LLM phrasing/translation only (Groq free / Anthropic opt-in)]
                                                        ↓
                     [Streamlit command-center: scoreboard · grid map · attribution ·
                      anticipatory impact · enforcement + 5-language advisory]
```

The **Layer-2 JSON is the single interface** between the quantitative system and the
agent. The agent reads, ranks, phrases, translates — never computes. Layer boundaries are
also honesty boundaries.

---

## 8. Data Sources & Reproducibility

| Source | Access | License / cost | Used for |
|---|---|---|---|
| CPCB station history (Kaggle mirror `rohanrao/air-quality-data-in-india`) | Kaggle API | CC0, free | 2015-2020 hourly training/eval data (38 Delhi stations) |
| ERA5 meteorology | Open-Meteo Historical API | free, keyless | 8 exogenous weather features incl. boundary-layer height |
| VIIRS active fire | NASA FIRMS area API | free MAP_KEY | stubble-burning signal (attribution) |
| OpenAQ v3 | REST API, free key | CC BY | live/recent station route (implemented; demo uses replay) |
| Groq LLM | free API key | free tier | Layer-3 phrasing + translation (Anthropic opt-in alternative) |

All data is public and non-personal. Reproduction (README has the same commands):

```bash
pip install -r requirements.txt
python scripts/run_baselines.py --synthetic   # keyless smoke test of the whole harness
pytest -q                                     # 41 tests
# real pipeline:
python scripts/run_baselines.py && python scripts/train.py && python scripts/rescore.py
python scripts/early_warning.py && python scripts/health_impact.py
python scripts/build_layer2.py && python scripts/run_agent.py && python scripts/run_dashboard.py
```

`rescore.py` regenerates the exact benchmark/regime tables quoted here from the single
canonical checkpoint — no hand-maintained numbers anywhere in the repo.

---

## 9. Limitations & Honest Caveats

Stated first, because they are the best evidence the rest is real:

1. **The "live" demo is a historical replay** of the Nov-2019 severe episode. It is not a
   live feed, and every screen says so.
2. **Out-of-distribution failure, disclosed:** in the clean-air COVID-lockdown slice the
   model *loses* to persistence (−15 to −25%). Trained on four polluted winters, it
   over-predicts when the world shifts. (RevIN, the textbook fix, was tried — it wrecked
   the severe-episode skill and was reverted, with numbers.)
3. **Attribution is gradient saliency, not causal chemistry.** It is validated
   *indicatively* against published Delhi apportionment, and labelled saliency — we do not
   claim a WRF-Chem-grade 29-source inventory, and we do not compete with the DSS's
   physics; we target its documented severe-episode and public-access gaps.
4. **Onset recall is 15–23%,** not a solved problem — it is the only anticipatory signal
   on those events (reactive = 0%), and we publish the full table.
5. **Exposure figures use uniform population density** (WorldPop upgrade path noted); we
   report exposure, never attributable deaths.
6. Single split (no rolling backtest), fixed ARIMA order, regional (not per-station) fire
   signal, ~1-month conformal calibration window on the replay snapshot — all stated in
   the repo docs.

---

## 10. Ethics & Data Privacy

- **All data is public, aggregate, and non-personal** (government station readings,
  satellite fire pixels, reanalysis weather, public population totals). No personal data is
  collected, processed, or needed anywhere in the system.
- **Advisories are one-way broadcasts** derived from public forecasts; no citizen
  tracking, accounts, or location capture.
- **The LLM cannot fabricate:** it is constrained to phrase and translate deterministic
  output, translations are script-validated, and a failed validation is omitted rather
  than shipped — a garbled health advisory is worse than none.
- **Enforcement recommendations name zones and source categories, never entities** — the
  system prioritises *where to inspect*, it does not accuse; the decision and due process
  remain human.
- **Failure disclosure as an ethical stance:** for a system whose output could influence
  public-health behaviour, we consider the COVID-slice failure, the onset-recall ceiling,
  and the replay nature of the demo to be safety-relevant disclosures, not marketing
  choices.
