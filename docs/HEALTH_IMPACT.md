# Self-Computed Health-Exposure Impact

Derived by `scripts/health_impact.py` from the Layer-2 1 km forecast grid for the replay snapshot issued **2019-11-03 11:00:00**. Population figures are published NCT Delhi values (2020 projection **19.5 M** people over **1,484 km²**); we apply them as a **uniform-density approximation** (the WorldPop 100 m upgrade path is noted below). We report *exposure*, not deaths.

| horizon | grid cells | share forecast Severe (>250) | people in Severe air | pop-weighted mean PM2.5 | person-hours in Severe |
|:--------|-----------:|-----------------------------:|---------------------:|------------------------:|-----------------------:|
| 24h | 2,700 | 100% | 19.5 M | 486 µg/m³ | 468 M person-h |
| 48h | 2,700 | 100% | 19.5 M | 485 µg/m³ | 936 M person-h |
| 72h | 2,700 | 100% | 19.5 M | 379 µg/m³ | 1402 M person-h |

## Why the forecast matters (anticipatory vs reactive)

A reactive monitor acts at 0 h — once **~20 M** residents are already breathing Severe air. AirSentinel places the same population in Severe air **up to 72 h ahead** with a calibrated probability per zone, so enforcement (the agent's ranked traffic/industry and stubble-burning zones) and health advisories can act *before* the exposure, not after. Even a modest cut in peak exposure, applied 1-3 days earlier across a population this size, is measured in **millions of person-hours** of avoided Severe-air exposure — the quantity this table makes explicit.

## Caveats (stated plainly)

- **Uniform density** over NCT Delhi. Real density varies ~10× across the city; the honest upgrade is WorldPop 100 m gridded population per cell ([hub.worldpop.org](https://hub.worldpop.org/)). Labelled, not hidden.
- The grid bbox is somewhat larger than NCT proper; shares are of the forecast grid.
- **Exposure, not mortality.** We do not compute attributable deaths (that needs a concentration-response function + baseline rates). India's ~**1.67 M/yr** air-pollution mortality (Lancet Planetary Health) is context, cited, not self-computed.
