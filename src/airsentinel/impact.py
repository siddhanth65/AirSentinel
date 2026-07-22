"""Self-computed Severe-exposure figures from Layer-2 grid cells.

Single implementation shared by scripts/health_impact.py and the dashboard so the two can
never disagree. Population figures are published NCT Delhi values, applied as a labelled
uniform-density approximation (see docs/HEALTH_IMPACT.md for the caveats).
"""
from __future__ import annotations

# Published, verifiable references (do not invent):
NCT_POP_2020 = 19_500_000       # NCT Delhi 2020 projection (2011 census 16.75M)
NCT_AREA_KM2 = 1484             # NCT Delhi area, km^2
SEVERE = 250.0                  # India CPCB 'Severe' PM2.5 threshold, ug/m3


def severe_exposure(cells: list[dict]) -> dict:
    """From Layer-2 grid cells, per horizon: share of grid forecast Severe, the head-count
    of people in Severe air AT the t+h snapshot (uniform density), and the population-mean
    PM2.5. Plus one aggregate: person-hours of forecast Severe exposure over the outlook,
    as a trapezoidal integral of the head-count BETWEEN snapshots (deliberately NOT
    head-count x lead time — lead time is warning, not exposure duration).
    """
    horizons = sorted({c["horizon_h"] for c in cells})
    share_by_h: dict[int, float] = {}
    people_by_h: dict[int, float] = {}
    mean_pm_by_h: dict[int, float] = {}
    n_by_h: dict[int, int] = {}
    for h in horizons:
        hc = [c for c in cells if c["horizon_h"] == h and c["forecast_pm25"] is not None]
        n = len(hc)
        share = sum(1 for c in hc if c["forecast_pm25"] > SEVERE) / n if n else 0.0
        share_by_h[h] = share
        people_by_h[h] = NCT_POP_2020 * share
        mean_pm_by_h[h] = sum(c["forecast_pm25"] for c in hc) / n if n else 0.0
        n_by_h[h] = n
    hs = sorted(people_by_h)
    person_hours = sum(
        (people_by_h[a] + people_by_h[b]) / 2 * (b - a) for a, b in zip(hs, hs[1:])
    )
    return {
        "horizons": hs,
        "share_by_h": share_by_h,
        "people_by_h": people_by_h,
        "mean_pm_by_h": mean_pm_by_h,
        "cells_by_h": n_by_h,
        "person_hours_outlook": person_hours,
    }
