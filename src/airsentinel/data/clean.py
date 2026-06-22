"""Cleaning rules for CPCB/OpenAQ data (CLAUDE.md Section 6, Week 1).

Document every rule here — the report's reproducibility section references this file.
Key CPCB quirks: negative values, sentinel codes (e.g. 999), long missing gaps.
"""
from __future__ import annotations

import pandas as pd


def clean_measurements(
    df: pd.DataFrame,
    target_col: str = "pm25",
    invalid_values: list[float] | None = None,
    max_gap_interp_h: int = 3,
) -> pd.DataFrame:
    """Map invalid sentinels to NaN, then interpolate only short gaps.

    Long gaps are LEFT as NaN on purpose — the metrics layer drops NaN positions rather
    than scoring against fabricated fill values. Do not forward-fill across large gaps.
    """
    invalid_values = invalid_values or [-999, 999]
    out = df.copy()
    out[target_col] = out[target_col].mask(out[target_col].isin(invalid_values))
    out[target_col] = out[target_col].mask(out[target_col] < 0)
    # interpolate short gaps per station
    if "station_id" in out.columns:
        out[target_col] = (
            out.groupby("station_id")[target_col]
            .transform(lambda s: s.interpolate(limit=max_gap_interp_h, limit_area="inside"))
        )
    else:
        out[target_col] = out[target_col].interpolate(limit=max_gap_interp_h, limit_area="inside")
    return out
