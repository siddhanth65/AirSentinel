# DLinear vs ST-GNN — overall RMSE vs severe-episode RMSE

DLinear (decomp + linear, closed-form ridge) is a deliberately strong simple baseline. It **beats the tail-weighted ST-GNN on overall RMSE** — an honest result we report. But it is an MSE-style point forecaster: like persistence it smooths the peaks, so it does **not** win the severe-pollution episodes the ST-GNN is tuned for, and it cannot produce the spatial grid, source attribution, or agent that the differentiable graph model powers. The graph model earns its place on the decision-relevant episodes + the Layer 2/3 stack, not on average RMSE.

| horizon | persistence ep-RMSE | DLinear ep-RMSE (impr) | ST-GNN ep-RMSE (impr) |
|:--------|--------------------:|:-----------------------|:----------------------|
| 24h | 169.64 | 169.34 (+0.2%) | 169.14 (+0.3%) |
| 48h | 182.76 | 194.69 (-6.5%) | 187.05 (-2.3%) |
| 72h | 198.74 | 213.08 (-7.2%) | 191.60 (+3.6%) |
