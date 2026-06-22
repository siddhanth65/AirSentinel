"""Station graph construction (CLAUDE.md Section 4, Layer 1 / Week 1).

Nodes = CPCB stations. Default edges = k-nearest by great-circle distance (simple, robust).
Wind-direction weighting is a stretch goal — do not start there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def build_station_graph(stations: pd.DataFrame, k: int = 6) -> dict:
    """Return edge_index (2 x E) and edge_weight (E,) for a k-NN inverse-distance graph.

    Args:
        stations: DataFrame with ['station_id', 'lat', 'lon'].
    Returns:
        {'node_ids': [...], 'edge_index': np.ndarray(2,E), 'edge_weight': np.ndarray(E,)}
        edge_index uses positional node indices (0..N-1) matching node_ids order — this is
        the format PyTorch Geometric expects.
    """
    ids = stations["station_id"].tolist()
    n = len(ids)
    lats = stations["lat"].to_numpy()
    lons = stations["lon"].to_numpy()

    src, dst, w = [], [], []
    for i in range(n):
        dists = np.array([_haversine_km(lats[i], lons[i], lats[j], lons[j]) for j in range(n)])
        dists[i] = np.inf
        neighbors = np.argsort(dists)[:k]
        for j in neighbors:
            src.append(i)
            dst.append(int(j))
            w.append(1.0 / (dists[j] + 1e-6))  # inverse distance
    return {
        "node_ids": ids,
        "edge_index": np.array([src, dst], dtype=np.int64),
        "edge_weight": np.array(w, dtype=np.float32),
    }
