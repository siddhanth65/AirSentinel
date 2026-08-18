"""Layer 3 — enforcement prioritization (CLAUDE.md Section 4 / Week 4).

HARD CONSTRAINT #3: the agent NEVER invents a number. The ranking is computed in PYTHON
here from the real Layer-2 JSON (forecast PM2.5 + source attribution); the LLM is used ONLY
to phrase the already-ranked, grounded records into readable recommendations. Every figure
it emits must be present in the records we hand it. This separation is what makes the layer
auditable rather than a chatbot.
"""
from __future__ import annotations

import json
from collections import defaultdict

from .llm import chat

SYSTEM_PROMPT = """You are an air-quality enforcement assistant for a city pollution \
control board. You are given a JSON list of zones, already ranked by predicted pollution \
contribution, each with a source-attribution breakdown. Your ONLY job is to phrase each \
item as one clear, actionable enforcement recommendation.
Rules you must follow exactly:
- Never introduce a number, percentage, or zone that is not present in the provided JSON.
- Always cite the supporting numbers (forecast PM2.5, the calibrated p_severe probability, the
  dominant source %) next to each item.
- Tie the action to the DOMINANT attributed source (biomass_fire -> stubble/open-burning \
controls; traffic_industry -> traffic/industrial inspection; meteorology -> advisory only, \
since weather is not enforceable).
- Do not promise legal or regulatory outcomes. Keep each item to 1-2 sentences.
Return a numbered list, most urgent first."""


# Central Delhi reference point (Connaught Place ~28.61N, 77.21E) for compass zone labels.
_CENTER_LAT, _CENTER_LON = 28.61, 77.21


def zone_name(lat: float, lon: float) -> str:
    """Deterministic compass label for a zone relative to central Delhi.

    A human-readable handle for citizens/officers ("North-West Delhi"), computed from
    geometry only — never an invented place name. The exact coordinates stay in the
    record for auditability (Hard Constraint #3).
    """
    dlat, dlon = lat - _CENTER_LAT, lon - _CENTER_LON
    ns = "North" if dlat > 0.03 else ("South" if dlat < -0.03 else "")
    ew = "East" if dlon > 0.03 else ("West" if dlon < -0.03 else "")
    if not ns and not ew:
        return "Central Delhi"
    return f"{ns}-{ew} Delhi" if ns and ew else f"{ns or ew} Delhi"


def rank_enforcement_actions(
    layer2: dict,
    top_k: int = 5,
    horizon_h: int | None = None,
    zone_round: float = 0.05,
) -> list[dict]:
    """Aggregate the 1km grid cells into ~5km zones and rank by enforceable pollution load.

    `layer2` is the parsed Layer-2 JSON (dict). Cells are binned by rounded lat/lon so the
    ranking returns distinct geographic zones rather than adjacent 1km cells. Score =
    mean forecast PM2.5 x enforceable source share (traffic/industry + biomass fire). Returns
    grounded records carrying the exact numbers used, so phrasing + dashboard can cite them.
    """
    cells = layer2.get("cells", [])
    horizons = sorted({c["horizon_h"] for c in cells})
    if not horizons:
        return []
    h = horizon_h or horizons[-1]  # default: longest lead time (most actionable)

    bins: dict[tuple, list[dict]] = defaultdict(list)
    for c in cells:
        if c["horizon_h"] != h or c["forecast_pm25"] is None:
            continue
        key = (round(c["lat"] / zone_round) * zone_round, round(c["lon"] / zone_round) * zone_round)
        bins[key].append(c)

    scored = []
    for (zlat, zlon), group in bins.items():
        n = len(group)
        pm = sum(c["forecast_pm25"] for c in group) / n
        # mean attribution over the zone (may be absent -> treat as unknown / not enforceable)
        attr_cells = [c["attribution"] for c in group if c.get("attribution")]
        if attr_cells:
            met = sum(a["meteorology"] for a in attr_cells) / len(attr_cells)
            fire = sum(a["biomass_fire"] for a in attr_cells) / len(attr_cells)
            traf = sum(a["traffic_industry"] for a in attr_cells) / len(attr_cells)
        else:
            met = fire = traf = float("nan")
        enforceable = (0.0 if traf != traf else traf) + (0.0 if fire != fire else fire)
        # dominant *enforceable* source label
        dom = "traffic_industry" if (traf == traf and traf >= fire) else "biomass_fire"
        if not attr_cells:
            dom = "unknown"
        cat = max((c["forecast_aqi_category"] for c in group), key=lambda x: x or "")
        excs = [c["exceedance_prob_250"] for c in group if c.get("exceedance_prob_250") is not None]
        p_severe = round(sum(excs) / len(excs), 3) if excs else None
        scored.append({
            "zone_name": zone_name(zlat, zlon),
            "zone_lat": round(zlat, 3),
            "zone_lon": round(zlon, 3),
            "horizon_h": h,
            "forecast_pm25": round(pm, 1),
            "aqi_category": cat,
            "p_severe": p_severe,  # calibrated P(PM2.5 > 250), split-conformal
            "meteorology_pct": None if met != met else round(met * 100, 1),
            "biomass_fire_pct": None if fire != fire else round(fire * 100, 1),
            "traffic_industry_pct": None if traf != traf else round(traf * 100, 1),
            "dominant_enforceable_source": dom,
            "priority_score": round(pm * enforceable, 2),
            "n_cells": n,
        })

    scored.sort(key=lambda r: r["priority_score"], reverse=True)
    return scored[:top_k]


def phrase_recommendations(ranked: list[dict], **llm_kwargs) -> str:
    """Use the LLM ONLY to phrase the already-ranked, grounded records (Groq by default).

    The model must echo the supplied numbers, never generate new ones.
    """
    if not ranked:
        return "No zones to rank (empty Layer-2 input)."
    user = (
        "Phrase these ranked zones as enforcement recommendations. Use ONLY these numbers:\n\n"
        + json.dumps(ranked, indent=2)
    )
    return chat(SYSTEM_PROMPT, user, **llm_kwargs)
