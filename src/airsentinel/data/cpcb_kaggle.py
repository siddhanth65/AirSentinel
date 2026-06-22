"""CPCB historical loader via the Kaggle mirror — DEPTH source (Week 1, backup to OpenAQ).

OpenAQ v3 has a 2018->2025 Delhi pm25 gap (see openaq.py header). For a multi-season
benchmark (several Oct-Jan windows) we use the canonical, clean CPCB mirror on Kaggle:

    Dataset: rohanrao/air-quality-data-in-india   (CC0; CPCB-sourced, 2015-2020)
    Files used:
      - station_hour.csv : StationId, Datetime, PM2.5, PM10, NO, NO2, ..., CO, SO2, O3, AQI, ...
      - stations.csv     : StationId, StationName, City, State, Status

This is a REAL public source (Hard Constraint #5). It is CPCB data; cite both CPCB and the
Kaggle mirror in the report's data-sources section.

Acquisition (two paths, documented for reproducibility — Section 10):
  1. Auto (needs Kaggle creds in ~/.kaggle/kaggle.json):
         python -c "from airsentinel.data.cpcb_kaggle import download; download()"
  2. Manual: download the dataset from kaggle.com/datasets/rohanrao/air-quality-data-in-india,
     unzip station_hour.csv + stations.csv into data/raw/cpcb_kaggle/.

Output contract matches openaq.fetch_measurements:
    ['datetime','station_id','station_name','lat','lon','pm25','pm10','no2','so2','co','o3']
NOTE: the Kaggle mirror has no station coordinates; lat/lon are NaN here. They are not needed
for the baseline (persistence/ARIMA); attach them before building the station graph (Week 2)
by name-matching to OpenAQ station coordinates or a CPCB station-location table.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KAGGLE_DATASET = "rohanrao/air-quality-data-in-india"
DEFAULT_DIR = "data/raw/cpcb_kaggle"

# Kaggle column name -> our contract column name
COLUMN_MAP = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "NO2": "no2",
    "SO2": "so2",
    "CO": "co",
    "O3": "o3",
}


def download(dest: str | Path = DEFAULT_DIR) -> Path:
    """Download + unzip the dataset via the Kaggle API.

    Auth: set KAGGLE_API_TOKEN (new-style KGAT_ key) in .env or env, OR put the legacy
    kaggle.json at ~/.kaggle/kaggle.json. The KGAT_ key can also be written to
    ~/.kaggle/access_token (no JSON wrapper needed).
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:  # pragma: no cover
        pass
    import os
    token = os.getenv("KAGGLE_API_TOKEN")
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token  # ensure set for kaggle SDK
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "kaggle package not available. `pip install kaggle`."
        ) from e
    api = KaggleApi()
    api.authenticate()
    print(f"[cpcb_kaggle] downloading {KAGGLE_DATASET} -> {dest}")
    api.dataset_download_files(KAGGLE_DATASET, path=str(dest), unzip=True)
    return dest


def load_cpcb_kaggle(
    raw_dir: str | Path = DEFAULT_DIR,
    city: str = "Delhi",
    auto_download: bool = False,
    coord_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Load Delhi hourly CPCB data from the Kaggle mirror into the project's long contract.

    Args:
        raw_dir: directory holding station_hour.csv + stations.csv.
        city: city filter (matched against stations.csv City column).
        auto_download: if files are missing and creds exist, fetch them first.
        coord_csv: optional path to a CSV with columns [station_name, lat, lon] for
            name-based coordinate attachment (Kaggle stations.csv has no coords). If None,
            lat/lon are NaN (fine for baselines; required before graph construction, Week 2).
            A pre-built CSV is written to data/interim/delhi_station_coords.csv when the
            OpenAQ fetcher runs — pass that path here for the combined loader.
    """
    raw_dir = Path(raw_dir)
    sh_fp = raw_dir / "station_hour.csv"
    st_fp = raw_dir / "stations.csv"

    if not (sh_fp.exists() and st_fp.exists()):
        if auto_download:
            download(raw_dir)
        if not (sh_fp.exists() and st_fp.exists()):
            raise FileNotFoundError(
                f"Missing {sh_fp} / {st_fp}. Download {KAGGLE_DATASET} into {raw_dir} "
                "(see module docstring for the two acquisition paths)."
            )

    stations = pd.read_csv(st_fp)
    delhi = stations[stations["City"].str.strip().str.lower() == city.lower()]
    if delhi.empty:
        raise ValueError(f"no stations for city={city} in {st_fp}")
    keep_ids = set(delhi["StationId"])
    name_by_id = dict(zip(delhi["StationId"], delhi["StationName"]))

    # optionally attach coordinates by name-matching against a coord lookup CSV
    coord_lookup: dict[str, tuple] = {}
    if coord_csv is not None:
        clookup = pd.read_csv(coord_csv)
        for _, r in clookup.iterrows():
            coord_lookup[str(r["station_name"]).lower().strip()] = (r["lat"], r["lon"])

    lat_by_id, lon_by_id = {}, {}
    for sid, name in name_by_id.items():
        norm = name.lower().strip()
        if norm in coord_lookup:
            lat_by_id[sid], lon_by_id[sid] = coord_lookup[norm]

    print(f"[cpcb_kaggle] {len(keep_ids)} {city} stations in mirror "
          f"({len(lat_by_id)} with coordinates)")

    # station_hour.csv is large; read only needed columns and filter to the city.
    usecols = ["StationId", "Datetime", *COLUMN_MAP.keys()]
    hours = pd.read_csv(sh_fp, usecols=lambda c: c in usecols)
    hours = hours[hours["StationId"].isin(keep_ids)].copy()

    hours = hours.rename(columns={"StationId": "station_id", "Datetime": "datetime", **COLUMN_MAP})
    hours["datetime"] = pd.to_datetime(hours["datetime"])  # already IST in this dataset
    hours["station_name"] = hours["station_id"].map(name_by_id)
    hours["lat"] = hours["station_id"].map(lat_by_id)
    hours["lon"] = hours["station_id"].map(lon_by_id)

    # ensure all six pollutant columns exist
    for col in COLUMN_MAP.values():
        if col not in hours.columns:
            hours[col] = pd.NA

    ordered = ["datetime", "station_id", "station_name", "lat", "lon", *COLUMN_MAP.values()]
    out = hours[ordered].sort_values(["station_id", "datetime"]).reset_index(drop=True)
    print(
        f"[cpcb_kaggle] loaded {len(out):,} hourly rows, "
        f"{out['datetime'].min()} -> {out['datetime'].max()}"
    )
    return out
