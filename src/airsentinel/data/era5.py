"""ERA5 meteorology ingestion via Copernicus CDS (cdsapi) — Week 1.

Variables we want as exogenous features (CLAUDE.md Section 4):
  10m u/v wind components (-> speed/direction), 2m temperature, relative humidity,
  boundary layer height. Match the station time range and bbox.

STUB. Implement in Week 1 once CDS creds are in ~/.cdsapirc.
Docs: https://cds.climate.copernicus.eu/ (register, accept ERA5 license).
"""
from __future__ import annotations

import pandas as pd


def fetch_era5(bbox: list[float], start: str, end: str, out_path: str) -> str:
    """Download ERA5 reanalysis for the bbox/timespan to a NetCDF at out_path.

    TODO(Week1): use cdsapi.Client().retrieve('reanalysis-era5-single-levels', {...}).
    Return the path to the downloaded .nc file.
    """
    raise NotImplementedError("Implement ERA5 cdsapi retrieve (Week 1).")


def era5_to_station_features(nc_path: str, stations: pd.DataFrame) -> pd.DataFrame:
    """Sample ERA5 grid at each station lat/lon -> long frame keyed by (station_id, datetime).

    TODO(Week1): open with xarray, nearest-neighbour select at station coords, derive
    wind speed/direction from u/v, return tidy DataFrame to join onto measurements.
    """
    raise NotImplementedError("Implement ERA5 -> station feature sampling (Week 1).")
