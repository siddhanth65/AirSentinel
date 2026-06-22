"""Layer 3 — citizen health advisory generation (CLAUDE.md Section 4 / Week 4).

Bilingual (English + Hindi) advisories grounded in the forecast AQI category. The health
guidance tier per category is fixed reference text (below) — the LLM translates/phrases it
for the specific zone/number, it does NOT invent health claims or numbers (Hard Constraint #3).
"""
from __future__ import annotations

# Standard CPCB AQI categories -> fixed health guidance (English). Reference, not invented.
AQI_GUIDANCE = {
    "Good": "Air quality is good. Enjoy normal outdoor activities.",
    "Satisfactory": "Air quality is acceptable. Sensitive individuals should monitor symptoms.",
    "Moderate": "Sensitive groups (children, elderly, respiratory/heart patients) should reduce "
    "prolonged outdoor exertion.",
    "Poor": "Reduce prolonged outdoor exertion. Sensitive groups should avoid outdoor activity.",
    "Very Poor": "Avoid outdoor exertion. Sensitive groups should remain indoors. Consider masks.",
    "Severe": "Avoid all outdoor activity. Keep windows closed; use air purifiers if available. "
    "Seek medical advice if symptoms occur.",
}


def generate_advisory(
    zone_id: str,
    aqi_category: str,
    forecast_pm25: float,
    horizon_h: int,
    languages: list[str] | None = None,
    model: str = "claude-opus-4-8",
) -> dict[str, str]:
    """Return {lang: advisory_text}. English is templated directly from AQI_GUIDANCE;
    Hindi (and others) come from the LLM translating the SAME grounded text (Week 4).

    The returned text must reference only the supplied category/number — nothing invented.
    """
    languages = languages or ["en", "hi"]
    base_en = (
        f"Zone {zone_id}: forecast PM2.5 of {forecast_pm25:.0f} ug/m3 in ~{horizon_h}h "
        f"(category: {aqi_category}). {AQI_GUIDANCE.get(aqi_category, 'Monitor air quality updates.')}"
    )
    out = {"en": base_en}
    others = [l for l in languages if l != "en"]
    if others:
        # TODO(Week4): call anthropic to translate base_en into each language faithfully.
        raise NotImplementedError(
            f"Wire LLM translation for {others} (Week 4). English advisory is ready: {base_en!r}"
        )
    return out
