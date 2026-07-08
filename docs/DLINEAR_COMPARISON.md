# DLinear vs ST-GNN — overall RMSE and severe-episode RMSE

DLinear (decomposition + linear, AAAI'23; closed-form ridge) is a deliberately strong, simple
baseline — the sanity check that keeps the graph model honest ("if a linear model wins, simplify").
All numbers below are shared-mask (every model scored on identical rows) on the fire-lagged,
leak-free canonical model.

## Overall RMSE (full test, impr vs persistence)

| model | 24h | 48h | 72h |
|---|---:|---:|---:|
| DLinear | **+6.7%** | +9.9% | +13.6% |
| ST-GNN (β=0.5) | +5.8% | +9.9% | **+14.6%** |

On flat full-test average the two are a **wash** — DLinear edges 24h, they tie at 48h, the
ST-GNN wins 72h. The full window is diluted by the clean-air COVID-lockdown tail. This is the
honest result after closing the fire-feature leak; we do not claim to beat DLinear everywhere on
average. The graph model separates from DLinear where it matters:

## Winter focus season (impr vs persistence)

ST-GNN +8.2 / +13.6 / **+17.7%** at 24/48/72h — clearly ahead in the high-pollution season.

## Severe-episode RMSE (observed PM2.5 > 250, impr vs persistence)

| horizon | persistence ep-RMSE | DLinear ep-RMSE (impr) | ST-GNN ep-RMSE (impr) |
|:--------|--------------------:|:-----------------------|:----------------------|
| 24h | 169.38 | 168.28 (+0.6%) | **163.72 (+3.3%)** |
| 48h | 182.44 | 193.98 (−6.3%) | **169.63 (+7.0%)** |
| 72h | 198.43 | 212.54 (−7.1%) | **183.03 (+7.8%)** |

On the severe-pollution episodes — the enforcement-relevant hours — DLinear, like persistence,
smooths the peaks and **loses** (−7.1% at 72h). The ST-GNN is the **only** model that beats
persistence there (+7.8% at 72h) — a **~15-point swing** over DLinear.

## Read-out

DLinear ties the ST-GNN on flat average but **fails on the two regimes that matter** (winter,
severe episodes), and it is a univariate point forecaster that cannot power the 1 km grid, source
attribution, or the agent. DLinear stays a valuable, honestly-reported baseline: it proves the
graph/temporal machinery is justified by the decision-relevant metrics, not average RMSE.
