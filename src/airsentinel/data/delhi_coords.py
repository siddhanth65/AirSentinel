"""Known coordinates for 38 Delhi CPCB CAAQMS monitoring stations.

Source: CPCB CAAQMS station list (public), cross-referenced with OpenAQ v3 metadata.
Used by cpcb_kaggle.load_cpcb_kaggle(coord_csv=...) and build_station_graph.

Keyed by the StationId field in rohanrao/air-quality-data-in-india (DL001..DL038).
Approximate accuracy: ~200m. Good enough for a 1km-resolution graph.
"""
from __future__ import annotations
import pandas as pd

# fmt: off
DELHI_STATION_COORDS: dict[str, tuple[float, float]] = {
    # StationId: (lat, lon)
    "DL001": (28.822, 77.136),   # Alipur
    "DL002": (28.647, 77.315),   # Anand Vihar
    "DL003": (28.695, 77.181),   # Ashok Vihar
    "DL004": (28.477, 77.114),   # Aya Nagar
    "DL005": (28.785, 77.041),   # Bawana
    "DL006": (28.750, 77.206),   # Burari Crossing
    "DL007": (28.565, 77.277),   # CRRI Mathura Road
    "DL008": (28.748, 77.116),   # DTU
    "DL009": (28.599, 77.215),   # Dr. Karni Singh Shooting Range
    "DL010": (28.578, 77.062),   # Dwarka Sector 8
    "DL011": (28.656, 77.316),   # East Arjun Nagar
    "DL012": (28.558, 77.088),   # IGI Airport T3
    "DL013": (28.678, 77.317),   # IHBAS Dilshad Garden
    "DL014": (28.629, 77.240),   # ITO
    "DL015": (28.730, 77.168),   # Jahangirpuri
    "DL016": (28.582, 77.232),   # Jawaharlal Nehru Stadium
    "DL017": (28.594, 77.225),   # Lodhi Road
    "DL018": (28.611, 77.233),   # Major Dhyan Chand National Stadium
    "DL019": (28.636, 77.199),   # Mandir Marg
    "DL020": (28.685, 77.077),   # Mundka
    "DL021": (28.607, 77.038),   # NSIT Dwarka
    "DL022": (28.607, 76.980),   # Najafgarh
    "DL023": (28.823, 77.102),   # Narela
    "DL024": (28.562, 77.258),   # Nehru Nagar
    "DL025": (28.688, 77.200),   # North Campus DU
    "DL026": (28.543, 77.276),   # Okhla Phase-2
    "DL027": (28.635, 77.298),   # Patparganj
    "DL028": (28.675, 77.130),   # Punjabi Bagh
    "DL029": (28.641, 77.145),   # Pusa (DPCC)
    "DL030": (28.643, 77.149),   # Pusa (IMD)
    "DL031": (28.564, 77.180),   # R K Puram
    "DL032": (28.730, 77.128),   # Rohini
    "DL033": (28.653, 77.144),   # Shadipur
    "DL034": (28.550, 77.220),   # Sirifort
    "DL035": (28.741, 77.230),   # Sonia Vihar
    "DL036": (28.531, 77.190),   # Sri Aurobindo Marg
    "DL037": (28.672, 77.316),   # Vivek Vihar
    "DL038": (28.707, 77.161),   # Wazirpur
}
# fmt: on


def as_dataframe() -> pd.DataFrame:
    """Return coords as DataFrame with [station_id, lat, lon] columns."""
    rows = [{"station_id": k, "lat": v[0], "lon": v[1]} for k, v in DELHI_STATION_COORDS.items()]
    return pd.DataFrame(rows)
