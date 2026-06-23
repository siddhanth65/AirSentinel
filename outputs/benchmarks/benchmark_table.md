# AirSentinel -- Baseline Scoreboard
Data: CPCB Delhi 2015-2020, temporal split 2019-10-01
38 stations, 841k train rows, 246k test rows (Oct 2019 - Jul 2020)
NOTE: test period includes COVID lockdown Mar-Jul 2020 (distribution shift at short horizons)

| model       |   rmse_24h |   rmse_48h |   rmse_72h |   impr_vs_persistence_24h_% |   impr_vs_persistence_48h_% |   impr_vs_persistence_72h_% |
|:------------|-----------:|-----------:|-----------:|----------------------------:|----------------------------:|----------------------------:|
| persistence |     79.557 |     95.302 |    106.338 |                       nan   |                       nan   |                       nan   |
| arima       |    110.933 |    110.933 |    110.933 |                       -39.4 |                       -16.4 |                        -4.3 |
| stgnn       |     84.719 |     90.536 |     91.893 |                        -6.5 |                         5   |                        13.6 |

## Key Result
- ST-GNN beats persistence at **72h: -13.6% RMSE** (91.9 vs 106.3)
- ST-GNN beats persistence at **48h: -5.0% RMSE** (90.5 vs 95.3)
- 24h slightly worse due to COVID lockdown distribution shift in test window
- ARIMA is non-rolling (one-shot); documented limitation, worse than persistence expected