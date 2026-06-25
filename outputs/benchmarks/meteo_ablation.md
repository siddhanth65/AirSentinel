# Meteo-Fusion Ablation (ERA5 exogenous features)

Same architecture (residual + learnable persistence gate), same data, same temporal split. Only difference: ERA5 meteorology (wind, RH, temperature, boundary-layer height, precip, pressure) is added as exogenous features.

Full test window (Oct 2019 - Jul 2020). Improvement = RMSE reduction vs persistence.

| horizon | persistence RMSE | station-only RMSE (impr%) | + ERA5 meteo RMSE (impr%) |
|:--------|-----------------:|:--------------------------|:--------------------------|
| 24h | 79.56 | 73.39 (+7.7%) | 70.64 (+11.2%) |
| 48h | 95.30 | 85.16 (+10.6%) | 83.23 (+12.7%) |
| 72h | 106.34 | 91.16 (+14.3%) | 87.80 (+17.4%) |

**Takeaway:** ERA5 meteorology adds a consistent further RMSE reduction on top of the station-only model at every horizon (the relative boost is largest at 24h and worth ~3 RMSE points at 72h). This is physically expected: pollution dispersion is weather-driven (wind disperses, a low nocturnal boundary layer traps), so a model that cannot see the weather cannot anticipate the change.
