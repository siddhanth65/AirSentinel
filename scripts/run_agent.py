"""Layer 3 — run the agent over the Layer-2 JSON (CLAUDE.md Section 4 / Week 4).

Reads outputs/layer2_sample.json, ranks zones for enforcement (deterministic Python), then
uses the LLM (Groq by default, free) ONLY to phrase the grounded ranking and to translate
the grounded English advisory into Hindi. Every number is traceable to the Layer-2 JSON
(Hard Constraint #3). Writes outputs/agent_output.json — which contains NO API keys.

    python scripts/run_agent.py                 # Groq (free)
    AGENT_PROVIDER=anthropic python scripts/run_agent.py   # opt-in, bills per token
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Windows consoles default to cp1252 and crash printing Devanagari; force UTF-8 for stdout.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

from airsentinel.agent.enforcement import rank_enforcement_actions, phrase_recommendations
from airsentinel.agent.advisory import generate_advisory

LAYER2 = REPO_ROOT / "outputs" / "layer2_sample.json"
OUT = REPO_ROOT / "outputs" / "agent_output.json"


def main() -> None:
    if not LAYER2.exists():
        raise SystemExit(f"No {LAYER2}. Run scripts/build_layer2.py first.")
    layer2 = json.loads(LAYER2.read_text(encoding="utf-8"))

    # 1) deterministic enforcement ranking (numbers come straight from the JSON)
    ranked = rank_enforcement_actions(layer2, top_k=5)
    print(f"[agent] ranked {len(ranked)} zones at {ranked[0]['horizon_h']}h" if ranked else "[agent] no zones")
    for r in ranked:
        print(f"  ({r['zone_lat']},{r['zone_lon']})  PM2.5={r['forecast_pm25']} {r['aqi_category']}  "
              f"dom={r['dominant_enforceable_source']}  score={r['priority_score']}")

    # 2) LLM phrasing of the grounded ranking + bilingual advisory for the worst zone
    print("[agent] phrasing recommendations (LLM)...")
    enforcement_text = phrase_recommendations(ranked)

    top = ranked[0]
    zone_id = f"{top['zone_lat']},{top['zone_lon']}"
    print("[agent] generating EN/HI advisory for top zone...")
    advisory = generate_advisory(
        zone_id=zone_id,
        aqi_category=top["aqi_category"],
        forecast_pm25=top["forecast_pm25"],
        horizon_h=top["horizon_h"],
        languages=["en", "hi"],
        p_severe=top.get("p_severe"),
    )

    import os
    payload = {
        "generated_for_datetime": layer2.get("generated_for_datetime"),
        "is_simulated_replay": layer2.get("is_simulated_replay"),
        "provider": (os.getenv("AGENT_PROVIDER") or "groq"),
        "enforcement_ranked": ranked,          # grounded numbers (auditable)
        "enforcement_text": enforcement_text,  # LLM phrasing of the above
        "advisory": {"zone": zone_id, **advisory},
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[agent] wrote {OUT}  (no API keys in this file)")
    print("\n--- ENFORCEMENT (LLM-phrased, numbers from JSON) ---\n" + enforcement_text)
    print("\n--- ADVISORY (EN) ---\n" + advisory["en"])
    print("\n--- ADVISORY (HI) ---\n" + advisory.get("hi", "(none)"))


if __name__ == "__main__":
    main()
