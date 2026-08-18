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


# Unicode block per target language, for output validation (LLM translations occasionally
# leak characters from other scripts — e.g. a stray CJK glyph we caught in a Hindi output).
_SCRIPT_BLOCK = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "bn": (0x0980, 0x09FF),  # Bengali
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "ur": (0x0600, 0x06FF),  # Arabic
}


# Codepoint of digit zero per script, so a faithfully-localized number (e.g. Bengali ৩৮২
# for 382) is accepted — the grounded number survives, just in the reader's numerals.
_DIGIT_ZERO = {"hi": 0x0966, "bn": 0x09E6, "pa": 0x0A66, "ta": 0x0BE6, "ur": 0x06F0}


def _localized_digits(number: str, lang: str) -> str:
    zero = _DIGIT_ZERO.get(lang)
    if zero is None:
        return number
    return "".join(chr(zero + int(c)) if c.isdigit() else c for c in number)


def _bad_chars(text: str, lang: str) -> list[str]:
    """Characters in `text` from a script other than ASCII/Latin/punctuation/the target
    block (catches garbage like a stray CJK glyph mid-word). Empty list = clean."""
    block = _SCRIPT_BLOCK.get(lang)
    if block is None:
        return []
    lo, hi = block
    return [ch for ch in text
            if not (ord(ch) < 0x0370 or 0x2000 <= ord(ch) <= 0x20BF
                    or ord(ch) in (0x0964, 0x0965) or lo <= ord(ch) <= hi)]


def _translation_ok(text: str, lang: str, must_contain: str) -> bool:
    """Cheap sanity check on an LLM translation: the target script must be present, the
    grounded number must survive (ASCII or faithfully-localized numerals), and no character
    may come from an unexpected script. Never edits the text."""
    block = _SCRIPT_BLOCK.get(lang)
    number_ok = must_contain in text or _localized_digits(must_contain, lang) in text
    if block is None:  # unknown language code: only enforce the number
        return number_ok
    lo, hi = block
    has_target = any(lo <= ord(ch) <= hi for ch in text)
    return has_target and number_ok and not _bad_chars(text, lang)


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
        f"{zone_id}: air quality is forecast to be {aqi_category} in about {horizon_h} hours "
        f"(PM2.5 around {forecast_pm25:.0f} ug/m3).{prob} "
        f"{AQI_GUIDANCE.get(aqi_category, 'Monitor air quality updates.')}"
    )
    out = {"en": base_en}
    others = [l for l in languages if l != "en"]
    if others:
        from .llm import chat
        lang_names = {"hi": "Hindi", "bn": "Bengali", "pa": "Punjabi", "ur": "Urdu", "ta": "Tamil"}
        system = (
            "You are a faithful translator for public health advisories. Translate the user's "
            "English text EXACTLY into the requested language. Do not add, remove, or change any "
            "number, category name, or health instruction. Keep 'PM2.5' and the numeric value as-is. "
            "Use ONLY the target language's script (plus ASCII for numbers/units). For device or "
            "technical names with no common native word (e.g. 'air purifier'), transliterate the "
            "English term into the target script rather than borrowing another language's characters."
        )
        must_contain = f"{forecast_pm25:.0f}"
        for lang in others:
            target = lang_names.get(lang, lang)
            text = chat(system, f"Translate into {target}:\n\n{base_en}", **llm_kwargs)
            if not _translation_ok(text, lang, must_contain):
                # retry once WITH corrective feedback (a plain retry tends to repeat the
                # same glitch, e.g. Llama's CJK leak after Hindi "purifier")
                bad = ", ".join(repr(c) for c in _bad_chars(text, lang)[:5])
                note = (f" Your previous attempt contained invalid characters ({bad})."
                        if bad else " Your previous attempt dropped the numeric value.")
                text = chat(system, f"Translate into {target}.{note} Produce a clean "
                                    f"translation:\n\n{base_en}", **llm_kwargs)
            if _translation_ok(text, lang, must_contain):
                out[lang] = text
            else:  # never ship a garbled advisory; omitting beats fabricating (HC #3)
                print(f"[advisory] WARNING: {target} translation failed validation twice — omitted.")
    return out
