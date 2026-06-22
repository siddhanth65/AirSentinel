"""The Layer 2 -> Layer 3 contract (CLAUDE.md Section 4).

This structured JSON is the ONLY interface the agent may read from. Every number the
agent emits must be traceable to a field here (Hard Constraint #3). Defining the schema
explicitly is what keeps the agent honest.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class SourceAttribution:
    """Per-cell breakdown from SHAP on the model's exogenous features. Fractions sum ~1.0."""
    meteorology: float
    biomass_fire: float
    traffic_industry: float

    def normalized(self) -> "SourceAttribution":
        total = self.meteorology + self.biomass_fire + self.traffic_industry
        if total <= 0:
            return self
        return SourceAttribution(
            self.meteorology / total, self.biomass_fire / total, self.traffic_industry / total
        )


@dataclass
class GridCellForecast:
    zone_id: str
    lat: float
    lon: float
    horizon_h: int
    forecast_pm25: float
    forecast_aqi_category: str
    attribution: SourceAttribution
    uncertainty: float | None = None  # optional; include if model exposes it

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class Layer2Output:
    """Top-level object handed to the agent. Self-describing + provenance-stamped."""
    city: str
    generated_for_datetime: str
    is_simulated_replay: bool  # MUST be true if demo replays historical data (Honesty rule)
    cells: list[GridCellForecast] = field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        payload = {
            "city": self.city,
            "generated_for_datetime": self.generated_for_datetime,
            "is_simulated_replay": self.is_simulated_replay,
            "cells": [c.to_dict() for c in self.cells],
        }
        return json.dumps(payload, indent=indent)


def build_layer2_json(*args, **kwargs) -> str:
    """Assemble Layer2Output from gridded forecasts + SHAP attributions (Week 3).

    TODO(Week3): wire grid.interpolate output + attribution.shap_attrib output into
    GridCellForecast records, then serialize. Keep is_simulated_replay accurate.
    """
    raise NotImplementedError("Assemble Layer 2 JSON from grid + SHAP outputs (Week 3).")
