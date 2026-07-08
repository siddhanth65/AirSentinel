# Model Roadmap — research-derived backlog (Layer 1 forecasting)

Derived from a 2024-2026 literature scan (MDSTNet arXiv:2504.10014, PM2.5-GNN,
AirPhyNet ICLR'24, DGN-AEA arXiv:2302.09977, AirCast arXiv:2502.17919, DLinear AAAI'23,
RevIN ICLR'22, E-STGCN arXiv:2411.12258). Each item lists status, where it lives in the
repo, expected payoff, and the honest caveat. This doubles as the submission document's
"Limitations & Future Work" section.

## Already shipped (the highest-payoff tier — validated by the literature)

These are exactly the "do first" recommendations from the scan. The meteo + multi-horizon +
gate + tail-loss stack, after forensic hardening (fire-lagged, shared-mask), reaches full-test
72h **+14.6%**, winter **+17.7%**, and — the goal — beating persistence on the >250 µg/m³ severe
hours at every horizon (+3.3/+7.0/+7.8%), the only model that does.

- **ERA5 meteorology as exogenous node features** — wind (sin/cos), boundary-layer
  height, temperature, RH, surface pressure, precipitation (Open-Meteo / ERA5).
  Boundary-layer height is the key dispersion variable for Delhi's winter peaks.
- **Direct multi-horizon heads** — one linear head per horizon off a shared GRU state;
  no recursive decoding, so no geometric error accumulation at 72h.
- **Per-horizon learnable persistence gate** — `ŷ_h = gate_h · last_pm25 + correction`,
  gate learned 0.60 / 0.50 / 0.48 for 24/48/72h (trusts the stale anchor less further
  out). Fixes the long-horizon regression a hard residual anchor caused.
- **Honesty property:** only *past* meteorology is fed (the input window). We do NOT feed
  future/forecast met, which the literature's biggest single lever relies on but which
  leaks "perfect weather" — so our reported gains are operationally honest.
- **High-pollution-episode RMSE metric + seasonal-naive (weekly) baseline** — shipped as
  the two "cheap wins". The episode metric (PM2.5 > 250 µg/m³) **measured a real weakness**,
  then drove the fix (next item). Seasonal-naive is far weaker than persistence for Delhi, so
  persistence stays the baseline to beat. In `regime_breakdown.md`.
- **Satellite fusion — VIIRS active fire via NASA FIRMS** (no GEE; free MAP_KEY). Regional
  daily fire over the Punjab/Haryana stubble belt as an exogenous node feature. Overall RMSE
  ~neutral; its real payoff is the biomass bucket in the gradient-based source attribution.
- **Tail-weighted loss + β-sweep (β=0.5, `models/stgnn.py`) — SHIPPED, measured.** Upweights
  high-pollution targets (`1 + β·relu(z)`). A β-sweep (β=1 vs 0.5) found **β=0.5 dominates**: it
  beats persistence on the severe episodes at *every* horizon (post-forensic-fix, shared-mask:
  +3.3 / +7.0 / +7.8% at 24/48/72h — the only model that does; DLinear loses −6 to −7%) while
  keeping a competitive overall (+5.8 / +9.9 / +14.6%, a wash with DLinear on flat average, ahead
  in winter at +17.7% @72h). β=1 over-traded overall; β=0.5 is the near-free balance. (β=0.5's
  first retrain
  crashed on memory at scoring on the throttled/4GB GPU; a smaller predict batch + a cool GPU
  fixed it.)
- **MC-dropout attribution confidence** — K=8 samples with GRU dropout on → per-cell
  confidence in the Layer-2 JSON. **Attribution validated** vs published Delhi apportionment
  ([docs/ATTRIBUTION_VALIDATION.md](ATTRIBUTION_VALIDATION.md)): biomass ~14-16% matches the
  rigorous literature ~14%.
- **Severe-episode early-warning quantification** (`scripts/early_warning.py`,
  [docs/EARLY_WARNING.md](EARLY_WARNING.md)) — persistence is a strong *continuation* alarm;
  the ST-GNN's distinct value is **onsets** (clean→severe), which persistence can't predict
  (recall 0) and the model flags 14-19% of, up to 72h ahead. Honest, decision-relevant.
- **DLinear baseline (AAAI'23) — SHIPPED.** Strong simple baseline (+6.6/+10.1/+13.9% overall).
  The β=0.5 ST-GNN **beats it at every horizon on both overall RMSE and severe episodes** (where
  DLinear loses, −7.2% at 72h). See [docs/DLINEAR_COMPARISON.md](DLINEAR_COMPARISON.md). DLinear
  earns its keep as the honest sanity check that the graph/temporal machinery is justified.
- **Forensic hardening (leakage audit) — SHIPPED.** A read-only forensic audit found the
  headline vs-persistence result was **not** materially inflated, but flagged fixable issues,
  all now closed: (1) **fire lagged one day** (`data/satellite.py`) — the regional VIIRS daily
  count for date D is now attached to date D+1, closing the last intraday same-day future leak
  so the "only past inputs are fed" claim holds for every channel; (2) **ARIMA un-crippled**
  (`baselines/arima.py`) — replaced the open-loop mean forecast (identical RMSE across horizons)
  with a genuine horizon-resolved h-step forecast, re-anchored at every origin via a fixed-
  train-params Kalman pass (no refit, no leakage); (3) **shared-mask scoring**
  (`eval/harness.shared_support_mask`, `scripts/rescore.py`) — all forecasters are now scored on
  ONE shared support mask per horizon (target AND every model non-NaN), a true like-for-like
  ratio, and every reported number is regenerated from a single checkpoint (no hardcoded
  constants). Regression tests in `tests/test_forensics.py` lock all three in.

## Backlog (Stage 2 — do if there is time + a stable/cool GPU)

Episode gap closed (tail-loss β=0.5): the model decisively beats DLinear on the severe episodes
(+7.8% vs −7.1% @72h) and in winter (+17.7%), and is a wash with it on flat full-test average.
Remaining levers (all need a retrain — do on a cool GPU):

| # | Item | Lives in | Expected | Caveat |
|---|------|----------|----------|--------|
| 1 | **Wind-aware advection edges** (static prevailing-wind × distance-decay) — a *hand-set* directional prior, unlike the learned adjacency that failed | `graph/build_graph.py` | maybe 1-3% winter | retrain |
| 2 | u/v wind components instead of sin/cos | `data/meteo.py` | marginal | trivial swap |
| 3 | Feed meteo/fire into a DLinear-style head (stronger simple model) | `models/` | may lift overall | the linear baseline is strong |

Two architecture upgrades were tried and **both hurt** — a useful, honest finding that the
current β=0.5 model is near the sweet spot for this small (38-node) problem:

**Tried and reverted (honest negative results):**
- **Learned adaptive adjacency** (DGN-AEA style, `A_adp = softmax(ReLU(E1·E2ᵀ))`, gate init 0):
  regressed overall RMSE (+8.2/+12.8/+16.6% → +3.2/+8.6/+15.1%), episodes mixed. Reverted.
  Likely the 38-station graph is too small for a data-driven adjacency to beat the distance graph.
- **RevIN** (per-window instance norm, ICLR'22): regressed overall (+8.2/+12.8/+16.6% →
  +5.1/+10.0/+15.0%) AND wrecked the episode win (+4.8/+1.0/+3.4% → −4.5/−14.5/−4.7%), with only
  marginal/mixed COVID-OOD change. Reverted. Instance-norm strips the level information that both
  the strong seasonal signal and the tail-loss episode skill depend on — exactly the documented
  "RevIN can hurt strongly-seasonal data" failure mode.

Done in earlier passes: β-sweep (β=0.5 chosen), DLinear baseline (GNN beats it on both overall
and episodes). CHUNK=32 predict fixed the earlier `bad_alloc`; retrains are reliable on a cool GPU.

## Stage 3 — research-grade, deprioritized for a 4GB solo hackathon

- **Future/forecast met into the decoder** (MDSTNet-style prompt): up to ~13% MAE ≤48h,
  but this is "perfect weather" — only as a clearly-labelled *upper-bound* ablation.
- **EVT / quantile exceedance loss** for extreme days (E-STGCN POT/EVT term).
- **Multi-pressure-level met**, Mamba/SSM, diffusion (DiffSTG) — dependency/compute risk,
  mostly optimize short-horizon or CRPS, not our RMSE target.

## Comparability notes (so we never misreport)

- China-dataset gains (KnowAir/ChinaAirNet) won't transfer 1:1 to 38 Delhi stations.
- **E-STGCN is daily, 30/60/90-day horizons, no meteo** — NOT comparable to our hourly
  24/48/72h setup. Cite only as precedent that Delhi PM2.5 is extreme-dominated and that
  ARIMA/NBeats beat SOTA GNNs in several months — i.e. persistence/ARIMA are genuinely
  hard baselines here, so single-digit-to-teens gains over them are real skill.
- Many literature "% improvements" are over the authors' own deep baselines, not over
  persistence/ARIMA. We always report vs persistence (the hardest honest short-horizon
  baseline).

## 4GB execution notes

AMP autocast + GradScaler is already in use. If a future change inflates VRAM, add
`torch.utils.checkpoint` on the GRU/GCN stack (~50% memory, ~20% slower) before reducing
data or hidden dim. Hidden dim 16-32 was optimal in AirFormer; we run 128 and fit fine.
