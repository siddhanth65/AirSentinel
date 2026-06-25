"""Source attribution on the trained ST-GNN (CLAUDE.md Layer 2 / Week 3).

Produces per-station/per-cell contribution fractions (meteorology / biomass-fire /
traffic-industry) from REAL computed feature attributions — never hand-authored (Section 4).
The raw per-feature magnitudes come from STGNNForecaster.feature_attribution (gradient×input
saliency over the model's inputs; a SHAP-family local attribution, chosen over exact Shapley
for robustness on the GRU+GCNConv stack). attribute_cell groups those magnitudes into the
three source buckets below and normalises them to sum 1.
"""
from __future__ import annotations

import numpy as np

# Map model feature names -> attribution bucket. Names MUST match the ST-GNN feature
# columns (see models/stgnn.py METEO_FEATURES / SATELLITE_FEATURES / POLLUTANT_FEATURES).
# Rationale per bucket:
#   meteorology     -> dispersion drivers (wind, boundary-layer height, temp, RH, pressure, precip)
#   biomass_fire    -> regional VIIRS active fire (stubble burning) [satellite]
#   traffic_industry-> combustion tracers measured at stations: NO2 (traffic), CO (traffic),
#                      SO2 (industry/coal). NO2 is the canonical traffic tracer, so we use the
#                      station feature rather than redundant TROPOMI NO2.
# pm25/pm10/o3 and the time encodings are intentionally NOT bucketed: they are the
# autoregressive/PM signal and diurnal cycle, not a distinguishable emission source.
FEATURE_BUCKETS = {
    "temp": "meteorology",
    "rhum": "meteorology",
    "wspd": "meteorology",
    "pres": "meteorology",
    "prcp": "meteorology",
    "blh": "meteorology",
    "wdir_sin": "meteorology",
    "wdir_cos": "meteorology",
    "fire": "biomass_fire",
    "no2": "traffic_industry",
    "co": "traffic_industry",
    "so2": "traffic_industry",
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
