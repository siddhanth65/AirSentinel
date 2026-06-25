"""India CPCB AQI mapping for PM2.5 (the national standard, not US EPA).

Used to label forecast PM2.5 with the CPCB category that drives the health-advisory tier
(see agent/advisory.py AQI_GUIDANCE) and the dashboard colour scale. The category names
here MUST match the AQI_GUIDANCE keys exactly.

CPCB PM2.5 (24-h) sub-index breakpoints (concentration ug/m3 -> sub-index -> category):
    0-30    -> 0-50    Good
    31-60   -> 51-100  Satisfactory
    61-90   -> 101-200 Moderate
    91-120  -> 201-300 Poor
    121-250 -> 301-400 Very Poor
    251-380 -> 401-500 Severe   (above 380 the formula is extrapolated/clamped)
Note: the 'Severe' band starts at >250 ug/m3 — the same threshold as the episode metric
in eval/metrics.py, so the two stay consistent.
"""
from __future__ import annotations

import math

# (conc_lo, conc_hi, index_lo, index_hi, category)
_PM25_BREAKPOINTS = [
    (0.0, 30.0, 0.0, 50.0, "Good"),
    (30.0, 60.0, 51.0, 100.0, "Satisfactory"),
    (60.0, 90.0, 101.0, 200.0, "Moderate"),
    (90.0, 120.0, 201.0, 300.0, "Poor"),
    (120.0, 250.0, 301.0, 400.0, "Very Poor"),
    (250.0, 380.0, 401.0, 500.0, "Severe"),
]


def pm25_to_aqi_category(pm25: float) -> str:
    """Return the CPCB AQI category name for a PM2.5 concentration (ug/m3)."""
    if pm25 is None or (isinstance(pm25, float) and math.isnan(pm25)):
        return "Unknown"
    if pm25 <= 0:
        return "Good"
    for c_lo, c_hi, _, _, cat in _PM25_BREAKPOINTS:
        if pm25 <= c_hi:
            return cat
    return "Severe"  # above the top breakpoint


# Continuous colour ramp keyed to CPCB band edges (concentration ug/m3 -> RGB). The first
# six stops are the standard CPCB band colours; the last two extend a darkening tail above
# 250 so hyperlocal variation is still visible inside the 'Severe' band on Delhi peak days.
_COLOR_STOPS = [
    (0.0, (0, 153, 102)),     # Good
    (30.0, (160, 204, 51)),   # Satisfactory
    (60.0, (255, 222, 51)),   # Moderate
    (90.0, (255, 153, 51)),   # Poor
    (120.0, (204, 51, 51)),   # Very Poor
    (250.0, (128, 0, 38)),    # Severe
    (600.0, (40, 0, 10)),     # within-Severe darkening (visual aid only)
]


def pm25_to_color(pm25: float) -> list[int]:
    """Return an [R,G,B] colour for a PM2.5 value, interpolated along the CPCB ramp.

    Continuous so a near-uniform 'Severe' snapshot still shows spatial gradient. Bands
    still read true at the edges; the tail above 250 is a visual aid (tooltip shows the
    exact number + category).
    """
    if pm25 is None or (isinstance(pm25, float) and math.isnan(pm25)):
        return [150, 150, 150]
    if pm25 <= _COLOR_STOPS[0][0]:
        return list(_COLOR_STOPS[0][1])
    for (c0, rgb0), (c1, rgb1) in zip(_COLOR_STOPS, _COLOR_STOPS[1:]):
        if pm25 <= c1:
            t = (pm25 - c0) / (c1 - c0)
            return [int(round(a + t * (b - a))) for a, b in zip(rgb0, rgb1)]
    return list(_COLOR_STOPS[-1][1])


def pm25_to_aqi_subindex(pm25: float) -> float:
    """Return the numeric CPCB AQI sub-index for a PM2.5 concentration (ug/m3).

    Linear interpolation within the band; clamped to 500 above the top breakpoint.
    """
    if pm25 is None or (isinstance(pm25, float) and math.isnan(pm25)):
        return float("nan")
    if pm25 <= 0:
        return 0.0
    for c_lo, c_hi, i_lo, i_hi, _ in _PM25_BREAKPOINTS:
        if pm25 <= c_hi:
            return (i_hi - i_lo) / (c_hi - c_lo) * (pm25 - c_lo) + i_lo
    return 500.0
