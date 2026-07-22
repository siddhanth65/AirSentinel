"""Layer 3 agent — the deterministic, auditable ranking core (no LLM/network here).

Guards Hard Constraint #3 at the source: rank_enforcement_actions only surfaces numbers
that are present in the Layer-2 JSON.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airsentinel.agent.enforcement import rank_enforcement_actions  # noqa: E402


def _cell(lat, lon, h, pm, met, fire, traf):
    return {
        "zone_id": f"g_{lat}_{lon}", "lat": lat, "lon": lon, "horizon_h": h,
        "forecast_pm25": pm, "forecast_aqi_category": "Severe",
        "attribution": {"meteorology": met, "biomass_fire": fire, "traffic_industry": traf},
    }


def _layer2(cells):
    return {"city": "Delhi", "generated_for_datetime": "2019-11-03 11:00:00",
            "is_simulated_replay": True, "cells": cells}


def test_rank_orders_by_pm25_times_enforceable_share():
    # zone A: high pm25, high traffic -> high score; zone B: high pm25 but all meteorology
    a = [_cell(28.70, 77.10, 72, 400.0, 0.2, 0.1, 0.7)]
    b = [_cell(28.50, 77.30, 72, 400.0, 0.95, 0.0, 0.05)]
    ranked = rank_enforcement_actions(_layer2(a + b), top_k=5)
    assert len(ranked) == 2
    assert ranked[0]["zone_lat"] == 28.70  # enforceable share 0.8 beats 0.05
    assert ranked[0]["priority_score"] > ranked[1]["priority_score"]


def test_rank_only_reports_input_numbers():
    cells = [_cell(28.70, 77.10, 72, 362.7, 0.669, 0.148, 0.183)]
    r = rank_enforcement_actions(_layer2(cells), top_k=1)[0]
    assert r["forecast_pm25"] == 362.7
    assert r["traffic_industry_pct"] == 18.3   # 0.183 * 100, no invention
    assert r["biomass_fire_pct"] == 14.8
    assert r["dominant_enforceable_source"] == "traffic_industry"  # 0.183 > 0.148


def test_rank_aggregates_nearby_cells_into_one_zone():
    # two 1km cells in the same ~5km bin -> one zone, pm25 averaged
    cells = [_cell(28.700, 77.100, 72, 300.0, 0.5, 0.2, 0.3),
             _cell(28.701, 77.101, 72, 400.0, 0.5, 0.2, 0.3)]
    ranked = rank_enforcement_actions(_layer2(cells), top_k=5, zone_round=0.05)
    assert len(ranked) == 1
    assert ranked[0]["forecast_pm25"] == 350.0
    assert ranked[0]["n_cells"] == 2


def test_rank_respects_top_k_and_horizon():
    cells = []
    for i in range(8):
        cells.append(_cell(28.5 + i * 0.1, 77.1, 72, 100.0 + i * 10, 0.3, 0.3, 0.4))
        cells.append(_cell(28.5 + i * 0.1, 77.1, 24, 50.0, 0.3, 0.3, 0.4))  # different horizon
    ranked = rank_enforcement_actions(_layer2(cells), top_k=3)
    assert len(ranked) == 3
    assert all(r["horizon_h"] == 72 for r in ranked)  # defaults to longest horizon


# --- advisory translation validation (no LLM/network: pure validator logic) -----------

from airsentinel.agent.advisory import _translation_ok, _bad_chars, _localized_digits  # noqa: E402


def test_translation_rejects_foreign_script_glyph():
    # the real glitch we caught in a committed output: a CJK char inside Hindi text
    garbled = "खिड़कियां बंद रखें; वायु शुद्धिकरण器 का उपयोग करें। PM2.5 382"
    assert _bad_chars(garbled, "hi") == ["器"]
    assert not _translation_ok(garbled, "hi", "382")


def test_translation_accepts_clean_hindi_with_ascii_numbers():
    clean = "ज़ोन 28.6,77.3: PM2.5 का पूर्वानुमान 382 ug/m3 (श्रेणी: गंभीर)।"
    assert _translation_ok(clean, "hi", "382")


def test_translation_accepts_faithfully_localized_digits():
    # Bengali numerals preserve the grounded number — faithful, not fabricated
    assert _localized_digits("382", "bn") == "৩৮২"
    bengali = "জোন: পূর্বাভাস পিএম২.৫ এর ৩৮২ মাইক্রোগ্রাম।"
    assert _translation_ok(bengali, "bn", "382")


def test_translation_rejects_missing_number():
    no_number = "ज़ोन: वायु गुणवत्ता खराब है। बाहर न जाएं।"
    assert not _translation_ok(no_number, "hi", "382")


def test_translation_requires_target_script():
    english_only = "Zone 28.6,77.3: PM2.5 of 382 ug/m3."
    assert not _translation_ok(english_only, "hi", "382")


# --- health-exposure impact: person-hours must be an integral, not headcount x lead time

from airsentinel.impact import NCT_POP_2020, severe_exposure  # noqa: E402


def test_severe_exposure_headcount_is_snapshot_not_times_leadtime():
    # one cell per horizon, all Severe -> full population at every snapshot
    cells = [{"horizon_h": h, "forecast_pm25": 400.0} for h in (24, 48, 72)]
    exp = severe_exposure(cells)
    assert exp["people_by_h"][72] == NCT_POP_2020
    # trapezoid over 24->72h with constant headcount = pop * 48h -- NOT pop*24 + pop*48 + pop*72
    assert exp["person_hours_outlook"] == NCT_POP_2020 * 48
    wrong_old_formula = sum(NCT_POP_2020 * h for h in (24, 48, 72))
    assert exp["person_hours_outlook"] != wrong_old_formula


def test_severe_exposure_scales_with_severe_share():
    cells = ([{"horizon_h": 24, "forecast_pm25": 400.0}] +
             [{"horizon_h": 24, "forecast_pm25": 100.0}] * 3)  # 1 of 4 cells Severe
    exp = severe_exposure(cells)
    assert exp["share_by_h"][24] == 0.25
    assert exp["people_by_h"][24] == NCT_POP_2020 * 0.25
    assert exp["person_hours_outlook"] == 0  # single snapshot -> no interval to integrate
