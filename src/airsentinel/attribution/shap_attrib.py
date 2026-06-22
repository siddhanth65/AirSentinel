"""SHAP source attribution on the trained ST-GNN (CLAUDE.md Layer 2 / Week 3).

Produces per-zone, per-timestep contribution fractions (meteorology / biomass-fire /
traffic-industry) from REAL SHAP values — never hand-authored (Section 4). Group the
model's exogenous features into those three buckets and aggregate |SHAP| per bucket.
"""
from __future__ import annotations

import numpy as np

# Map model feature names -> attribution bucket. Extend as features are added.
FEATURE_BUCKETS = {
    "temp": "meteorology",
    "wind_speed": "meteorology",
    "wind_dir": "meteorology",
    "rh": "meteorology",
    "blh": "meteorology",
    "viirs_fire": "biomass_fire",
    "modis_aod": "biomass_fire",
    "s5p_no2": "traffic_industry",
}


def attribute_cell(shap_values: dict[str, float]) -> dict[str, float]:
    """Aggregate per-feature SHAP magnitudes into the three buckets, normalized to sum 1.

    Args:
        shap_values: {feature_name: shap_value} for one cell/timestep.
    """
    buckets = {"meteorology": 0.0, "biomass_fire": 0.0, "traffic_industry": 0.0}
    for feat, val in shap_values.items():
        bucket = FEATURE_BUCKETS.get(feat)
        if bucket:
            buckets[bucket] += abs(float(val))
    total = sum(buckets.values())
    if total <= 0:
        return buckets
    return {k: v / total for k, v in buckets.items()}


def compute_shap(model, background, samples):
    """Run SHAP on the trained ST-GNN's exogenous features (Week 3).

    TODO(Week3): use shap.DeepExplainer / GradientExplainer on the torch model's exogenous
    input branch, return per-sample feature attributions to feed attribute_cell.
    """
    raise NotImplementedError("Implement SHAP over ST-GNN exogenous features (Week 3).")
