# Positioning — what does AirSentinel add over what Delhi already has?

This is the judge question most teams won't even know to answer: **Delhi already has an
official air-quality forecast system.** Two, in fact, both run by IITM Pune (Ministry of
Earth Sciences). Honest positioning against them is a differentiator, not a weakness.

## The status quo

| System | What it is | Horizon / resolution | Access |
|---|---|---|---|
| **SAFAR** (since 2018) | IMD-operational forecast bulletin | ~72 h, station/city-level (not gridded) | public |
| **DSS v1.0** (since 2021) | WRF-Chem physics-based chemical-transport model with 29-source apportionment | 5 days; 400 m grid days 1–3, 10 km days 4–5 | **CAQM/government only — not public** |

Sources: SAFAR portal (safar.tropmet.res.in); DSS description paper, *Geosci. Model Dev.* 17,
2617 (2024), gmd.copernicus.org/articles/17/2617/2024; DSS portal ews.tropmet.res.in/dss.

Documented weaknesses of the status quo (all cited, none ours to assert):

1. **Severe-episode skill is the weak point.** The DSS paper itself states the system
   "cannot quantitatively capture AQI>400 (severe) conditions"; it runs on a static **2016
   emissions inventory** and its GOCART aerosol scheme lacks nitrate/SOA chemistry.
2. **CEEW independent audit (Oct 2025), "How Well Can Delhi Predict Air Quality?":** in
   winter 2024-25 the official system correctly predicted only **5 of 14 severe (AQI>400)
   days**, and consistently underpredicted PM10/PM2.5.
   (ceew.in/sites/default/files/ceew-how-well-can-delhi-predict-air-quality.pdf)
3. **The forecast→action gap.** CEEW: "All GRAP-III and GRAP-IV implementations in Delhi
   last winter were based on **observed** AQI levels, rather than forecasted levels." A
   forecast exists — enforcement still isn't forecast-driven, and DSS output never reaches
   the public.
4. SAFAR's Delhi accuracy is its weakest across covered cities (Normalized Gross Error
   ~35% for Delhi PM2.5 vs 13–20% elsewhere).

## Where AirSentinel fits (and what we do NOT claim)

**We do not claim to out-model WRF-Chem.** A national-institute chemical-transport
simulation is not solo-replicable in four weeks, and gradient-saliency attribution is not
a causal 29-source inventory. Stated plainly in Limitations.

AirSentinel targets the *two documented gaps*:

1. **Severe-episode anticipation — exactly where the official system fails.** Our
   tail-weighted ST-GNN is the **only model in our benchmark that beats persistence on
   severe (>250 µg/m³) hours at every horizon** (+3.3/+7.0/+7.8% RMSE at 24/48/72 h), is
   +17.7% at 72 h in the winter focus season, and flags 15–23% of clean→severe **onsets**
   up to 72 h ahead — the transitions a reactive trigger structurally never sees
   (persistence onset recall: 0). Every number computed on our own Delhi data
   (`outputs/benchmarks/`, `docs/EARLY_WARNING.md`).
2. **Closing the forecast→action loop, publicly and auditably.** The agent layer turns the
   forecast into (a) a ranked, source-attributed enforcement list and (b) multilingual
   citizen advisories with calibrated P(Severe) probabilities — every number traceable to
   the Layer-2 JSON. The government DSS offers none of this to the public; GRAP today acts
   on yesterday's air.

**Deployment framing:** AirSentinel is a **zero-new-hardware, software-only intelligence
layer** on top of Delhi's already-sunk CAAQMS investment (continuous stations cost
₹1.5–17.5 crore to set up and ~₹1.5 crore/year to run — the data is already being paid
for; the anticipation layer is what's missing). The same pipeline runs for any city with
CPCB-equivalent stations from one config file.

## One-line video/deck framing

> "Delhi's official early-warning system caught 5 of 14 severe days last winter, and GRAP
> was triggered on observed — not forecast — air. AirSentinel is built for exactly that
> gap: it is the only model on our benchmark that beats persistence on severe episodes,
> and it turns each forecast into ranked, auditable action 72 hours before the air turns."
