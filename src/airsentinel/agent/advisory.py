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
    p_severe: float | None = None,
    **llm_kwargs,
) -> dict[str, str]:
    """Return {lang: advisory_text}. English is templated directly from AQI_GUIDANCE (no LLM,
    fully grounded); Hindi (and any other language) is the LLM faithfully TRANSLATING that
    same grounded English — it never invents health claims or numbers (Hard Constraint #3).

    `p_severe` (calibrated split-conformal probability of PM2.5 > 250) is stated as a
    probability when provided — a grounded number, not an invented one.
    """
    languages = languages or ["en", "hi"]
    prob = f" There is a {p_severe*100:.0f}% probability of Severe (>250) air." if p_severe is not None else ""
    base_en = (
        f"Zone {zone_id}: forecast PM2.5 of {forecast_pm25:.0f} ug/m3 in ~{horizon_h}h "
        f"(category: {aqi_category}).{prob} {AQI_GUIDANCE.get(aqi_category, 'Monitor air quality updates.')}"
    )
    out = {"en": base_en}
    others = [l for l in languages if l != "en"]
    if others:
        from .llm import chat
        lang_names = {"hi": "Hindi", "bn": "Bengali", "pa": "Punjabi", "ur": "Urdu", "ta": "Tamil"}
        system = (
            "You are a faithful translator for public health advisories. Translate the user's "
            "English text EXACTLY into the requested language. Do not add, remove, or change any "
            "number, category name, or health instruction. Keep 'PM2.5' and the numeric value as-is."
        )
        for lang in others:
            target = lang_names.get(lang, lang)
            out[lang] = chat(system, f"Translate into {target}:\n\n{base_en}", **llm_kwargs)
    return out
