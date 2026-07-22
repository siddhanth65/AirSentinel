# Self-Computed Health-Exposure Impact

Derived by `scripts/health_impact.py` from the Layer-2 1 km forecast grid for the replay snapshot issued **2019-11-03 11:00:00**. Population figures are published NCT Delhi values (2020 projection **19.5 M** people over **1,484 km²**); we apply them as a **uniform-density approximation** (the WorldPop 100 m upgrade path is noted below). We report *exposure*, not deaths.

| horizon | grid cells | share forecast Severe (>250) | people in Severe air at t+h | pop-weighted mean PM2.5 |
|:--------|-----------:|-----------------------------:|----------------------------:|------------------------:|
| 24h | 2,700 | 100% | 19.5 M | 486 µg/m³ |
| 48h | 2,700 | 100% | 19.5 M | 485 µg/m³ |
| 72h | 2,700 | 100% | 19.5 M | 379 µg/m³ |

**Forecast Severe exposure over the 24→72 h outlook (trapezoid between snapshots): ~935 M person-hours.** Snapshot-interpolated (3 points), uniform-density — an order-of-magnitude exposure figure, stated as such.

## Why the forecast matters (anticipatory vs reactive)

A reactive monitor acts at 0 h — once **~20 M** residents are already breathing Severe air. AirSentinel places the same population in Severe air **up to 72 h ahead** with a calibrated probability per zone, so enforcement (the agent's ranked traffic/industry and stubble-burning zones) and health advisories can act *before* the exposure, not after — real lead time on exposure that is otherwise measured in **hundreds of millions of person-hours** across the outlook window.

## Caveats (stated plainly)

- **Uniform density** over NCT Delhi. Real density varies ~10× across the city; the honest upgrade is WorldPop 100 m gridded population per cell ([hub.worldpop.org](https://hub.worldpop.org/)). Labelled, not hidden.
- The grid bbox is somewhat larger than NCT proper; shares are of the forecast grid.
- **Head-count at t+h, not head-count × lead time.** The per-horizon column is the population in Severe air at that forecast snapshot; the single person-hours figure is a trapezoidal integral *between* snapshots over the 24→72 h outlook (3 points), not a continuous hourly integral.
- **Exposure, not mortality.** We do not compute attributable deaths (that needs a concentration-response function + baseline rates). Context, cited not self-computed: **1,718,000** deaths attributable to anthropogenic PM2.5 in India in **2022**, **$339.4 bn ≈ 9.5% of GDP** (*Lancet Countdown 2025*, India Data Sheet, Oct 2025).
