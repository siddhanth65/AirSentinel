"""SYNTHETIC data generator — PIPELINE SMOKE-TEST ONLY.

Hard Constraint #5 (CLAUDE.md): synthetic data must NEVER be presented as real in the
demo, document, or any reported benchmark. This exists solely so the harness, baselines,
and table-writer can be exercised end-to-end on Day 1, before real CPCB/OpenAQ data is
downloaded. Any benchmark number produced from this data is meaningless and must be
discarded the moment real data is wired in via openaq.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_delhi(
    n_days: int = 800,
    seed: int = 7,
    target_col: str = "pm25",
) -> pd.DataFrame:
    """Generate a single-station hourly PM2.5-like series with seasonality + noise.

    Shape matches what the real pipeline will emit: a long DataFrame with at least
    ['datetime', target_col]. Winter months are dirtier (mimics Delhi's Oct-Jan spike)
    so the temporal split + persistence dynamics behave realistically for a smoke test.
    """
    rng = np.random.default_rng(seed)
    periods = n_days * 24
    idx = pd.date_range("2022-01-01", periods=periods, freq="h")

    # annual cycle: high in winter (Nov-Jan), low in monsoon (Jul-Sep)
    day_of_year = idx.dayofyear.to_numpy()
    annual = 120 + 90 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    # diurnal cycle: morning + evening peaks
    hour = idx.hour.to_numpy()
    diurnal = 25 * np.sin(2 * np.pi * (hour - 8) / 24.0) + 15 * np.sin(2 * np.pi * (hour - 20) / 12.0)
    # autocorrelated noise (AR(1)) so persistence is genuinely competitive
    noise = np.zeros(periods)
    for t in range(1, periods):
        noise[t] = 0.85 * noise[t - 1] + rng.normal(0, 12)

    pm25 = np.clip(annual + diurnal + noise, 5, None)

    df = pd.DataFrame(
        {
            "datetime": idx,
            "station_id": "SYNTH-001",
            target_col: pm25,
            # crude exogenous stand-ins so the model code has columns to read
            "temp": 25 + 8 * np.cos(2 * np.pi * (day_of_year - 200) / 365.0) + rng.normal(0, 1, periods),
            "wind_speed": np.abs(rng.normal(2.0, 1.0, periods)),
            "rh": np.clip(60 + 20 * np.sin(2 * np.pi * day_of_year / 365.0) + rng.normal(0, 5, periods), 5, 100),
        }
    )
    df.attrs["SYNTHETIC"] = True
    return df
