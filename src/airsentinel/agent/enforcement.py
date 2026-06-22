"""Layer 3 — enforcement prioritization (CLAUDE.md Section 4 / Week 4).

HARD CONSTRAINT #3: the agent NEVER invents a number. It only reads, ranks, and phrases
fields from the Layer 2 JSON. Every figure in its output must be traceable to a cell.

Design: deterministic ranking is done in PYTHON (here) from the real attribution numbers;
Claude is used only to phrase the ranked, grounded result into readable recommendations.
This separation is what makes the layer auditable rather than a chatbot.
"""
from __future__ import annotations

import json

from ..attribution.schema import Layer2Output

SYSTEM_PROMPT = """You are an air-quality enforcement assistant for a city pollution \
control board. You will be given a JSON list of zones, each already ranked by predicted \
pollution contribution with a source-attribution breakdown. Your ONLY job is to phrase \
each item as a clear, actionable enforcement recommendation. \
Rules you must follow exactly:
- Never introduce a number, percentage, or zone that is not present in the provided JSON.
- Always show the supporting number next to each recommendation.
- Do not promise legal or regulatory outcomes.
- If the data is insufficient for a zone, say so rather than guessing.
"""


def rank_enforcement_actions(layer2: Layer2Output, top_k: int = 5) -> list[dict]:
    """Deterministically rank zones by forecast PM2.5 x traffic/industry share.

    Returns grounded records (no LLM yet) — each carries the exact numbers used, so the
    phrasing step and the dashboard can cite them.
    """
    scored = []
    for c in layer2.cells:
        attr = c.attribution.normalized()
        # priority = how bad x how actionable (traffic/industry + fire are enforceable)
        enforceable_share = attr.traffic_industry + attr.biomass_fire
        score = c.forecast_pm25 * enforceable_share
        scored.append(
            {
                "zone_id": c.zone_id,
                "horizon_h": c.horizon_h,
                "forecast_pm25": round(c.forecast_pm25, 1),
                "aqi_category": c.forecast_aqi_category,
                "traffic_industry_pct": round(attr.traffic_industry * 100, 1),
                "biomass_fire_pct": round(attr.biomass_fire * 100, 1),
                "meteorology_pct": round(attr.meteorology * 100, 1),
                "priority_score": round(score, 2),
            }
        )
    scored.sort(key=lambda r: r["priority_score"], reverse=True)
    return scored[:top_k]


def phrase_recommendations(ranked: list[dict], model: str = "claude-opus-4-8") -> str:
    """Optional: use Claude only to phrase the already-ranked, grounded list (Week 4).

    TODO(Week4): call anthropic with SYSTEM_PROMPT and json.dumps(ranked) as the user
    message. The model must echo the supplied numbers, not generate new ones. Verify the
    model id via /claude-api before shipping.
    """
    raise NotImplementedError(
        "Wire anthropic client to phrase the grounded ranking (Week 4). "
        f"Input is ready: {json.dumps(ranked)[:120]}..."
    )
