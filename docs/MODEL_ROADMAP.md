# Model Roadmap — research-derived backlog (Layer 1 forecasting)

Derived from a 2024-2026 literature scan (MDSTNet arXiv:2504.10014, PM2.5-GNN,
AirPhyNet ICLR'24, DGN-AEA arXiv:2302.09977, AirCast arXiv:2502.17919, DLinear AAAI'23,
RevIN ICLR'22, E-STGCN arXiv:2411.12258). Each item lists status, where it lives in the
repo, expected payoff, and the honest caveat. This doubles as the submission document's
"Limitations & Future Work" section.

## Already shipped (the highest-payoff tier — validated by the literature)

These are exactly the "do first" recommendations from the scan. The meteo + multi-horizon +
gate stack reached +17.4% full-test 72h; the **tail-weighted loss** then re-pointed the model
at the severe-pollution episodes (final canonical: full-test 72h **+12.8%**, winter **+14.9%**,
and — the goal — beating persistence on the >250 µg/m³ hours).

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
- **Tail-weighted loss (β=1, `models/stgnn.py`) — SHIPPED, measured A/B.** Upweights
  high-pollution targets (`1 + β·relu(z)`). It flipped the severe-episode RMSE from *losing*
  to persistence (−4.2 / −11.5 / −5.2% at 24/48/72h) to **tying/beating** it (+0.3 / −2.3 /
  **+3.6%**) — the enforcement-relevant regime. Deliberate cost, measured and accepted: lower
  overall/clean-air accuracy (full-test 72h +17.6% → +12.8%; the clean COVID OOD tail worse).
  We chose the enforcement-relevant side of the tradeoff. Tune β down for a middle ground.
- **MC-dropout attribution confidence** — K=8 samples with GRU dropout on → per-cell
  confidence in the Layer-2 JSON. **Attribution validated** vs published Delhi apportionment
  ([docs/ATTRIBUTION_VALIDATION.md](ATTRIBUTION_VALIDATION.md)): biomass ~14-16% matches the
  rigorous literature ~14%.

## Backlog (Stage 2 — do if Week 3/4 land with time to spare)

The headline episode gap is now closed (tail-weighted loss, above). Remaining levers:

| # | Item | Lives in | Expected | Caveat |
|---|------|----------|----------|--------|
| 1 | **Tune β / log1p(PM2.5) target** — sweep β∈{0.3,0.5} for a better overall-vs-episode balance than β=1 | `models/stgnn.py` | recover some overall RMSE while keeping the episode win | A/B; ~90min/run |
| 2 | **Wind-aware advection edges** (distance-decay × wind·bearing) + **learned adaptive adjacency** (A_adp = softmax(ReLU(E1·E2ᵀ))) | `graph/build_graph.py`, `models/stgnn.py` | ~2-6% RMSE (DGN-AEA) | low risk; 38×38 graph is free on VRAM |
| 3 | **DLinear baseline** (decomp + linear, direct multi-step) | `baselines/` | sanity check; "if GNN can't beat DLinear+met, simplify" | could beat our GNN (useful to know) |
| 4 | **RevIN** (reversible instance norm) + series decomposition | `models/stgnn.py` wrapper | 1-5%, near-free | A/B — can *hurt* strongly seasonal data |
| 5 | u/v wind components instead of sin/cos | `data/meteo.py` | marginal; composes with advection | trivial swap |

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
