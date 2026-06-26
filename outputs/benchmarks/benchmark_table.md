# AirSentinel -- Forecast Scoreboard (full test window)

Data: CPCB Delhi 2015-2020 (Delhi), temporal split at 2019-10-01 (ERA5 meteo fusion: on).
Improvement = RMSE reduction vs persistence. See `regime_breakdown.md` (winter / COVID) and `meteo_ablation.md`.

| model       |   rmse_24h |   rmse_48h |   rmse_72h |   impr_vs_persistence_24h_% |   impr_vs_persistence_48h_% |   impr_vs_persistence_72h_% |
|:------------|-----------:|-----------:|-----------:|----------------------------:|----------------------------:|----------------------------:|
| persistence |     79.557 |     95.302 |    106.338 |                       nan   |                       nan   |                       nan   |
| arima       |    110.933 |    110.933 |    110.933 |                       -39.4 |                       -16.4 |                        -4.3 |
| stgnn       |     77.048 |     89.515 |     92.676 |                         3.2 |                         6.1 |                        12.8 |

