# DLinear vs ST-GNN — overall RMSE and severe-episode RMSE

DLinear (decomposition + linear, AAAI'23; closed-form ridge) is a deliberately strong, simple
baseline — the sanity check that keeps the graph model honest ("if a linear model wins, simplify").

## Overall RMSE (full test, impr vs persistence)

| model | 24h | 48h | 72h |
|---|---:|---:|---:|
| DLinear | +6.6% | +10.1% | +13.9% |
| **ST-GNN (β=0.5)** | **+8.2%** | **+12.8%** | **+16.6%** |

The ST-GNN **beats DLinear at every horizon** on overall RMSE. (An earlier β=1 tail-loss model
*lost* to DLinear on overall RMSE — a finding we reported plainly. A β-sweep then found β=0.5
recovers the average accuracy while keeping the episode win below.)

## Severe-episode RMSE (observed PM2.5 > 250, impr vs persistence)

| horizon | persistence ep-RMSE | DLinear ep-RMSE (impr) | ST-GNN ep-RMSE (impr) |
|:--------|--------------------:|:-----------------------|:----------------------|
| 24h | 169.64 | 169.34 (+0.2%) | **161.48 (+4.8%)** |
| 48h | 182.76 | 194.69 (−6.5%) | **180.87 (+1.0%)** |
| 72h | 198.74 | 213.08 (−7.2%) | **192.08 (+3.4%)** |

On the severe-pollution episodes — the enforcement-relevant hours — DLinear, like persistence,
smooths the peaks and **loses** (−7.2% at 72h). The ST-GNN is the **only** model that beats
persistence there (+3.4% at 72h).

## Read-out

The ST-GNN wins on **both** overall RMSE **and** the severe episodes, and it is the
differentiable spatial model that powers the 1 km grid, source attribution, and the agent —
none of which a univariate point forecaster can do. DLinear stays a valuable baseline: it proves
the graph/temporal machinery earns its keep rather than being assumed.
