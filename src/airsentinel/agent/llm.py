"""Minimal provider-agnostic chat client for the Layer 3 agent.

Default provider is **Groq** (free, OpenAI-compatible) so running the agent / demo costs
nothing. Anthropic is supported but bills per token, so it is opt-in via AGENT_PROVIDER.

Uses `requests` (already a dependency) — no extra SDK. The API key is read from the
environment (.env, gitignored) and is NEVER logged, printed, or returned. Nothing in this
module writes the key anywhere.
"""
from __future__ import annotations

import os

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # pragma: no cover
    pass

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
# NOTE: Groq rotates its free model lineup (llama-3.3-70b was retired Aug 2026).
# Override with GROQ_MODEL in .env if this one disappears; list current models at
# https://api.groq.com/openai/v1/models
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"


def chat(
    system: str,
    user: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2500,  # reasoning models (gpt-oss) spend tokens thinking BEFORE answering
    timeout: int = 90,
) -> str:
    """Single-turn chat -> assistant text. Raises a clear error (without the key) on failure."""
    provider = (provider or os.getenv("AGENT_PROVIDER") or "groq").lower()

    if provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY missing (.env). Get a free key at https://console.groq.com/keys")
        for attempt in range(4):
            r = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": user}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=timeout,
            )
            if r.status_code == 429 and attempt < 3:  # free-tier TPM limit: wait and retry
                import time
                wait = float(r.headers.get("retry-after") or 25)
                print(f"[llm] Groq rate limit — retrying in {wait:.0f}s ({attempt + 1}/3)")
                time.sleep(wait + 1)
                continue
            if r.status_code != 200:
                raise RuntimeError(f"Groq API error {r.status_code}: {str(r.json())[:200]}")
            choice = r.json()["choices"][0]
            if choice.get("finish_reason") == "length" and attempt < 3:
                # truncated mid-answer (reasoning ate the budget) — retry with more room
                max_tokens = min(max_tokens * 2, 8000)
                print(f"[llm] output truncated — retrying with max_tokens={max_tokens}")
                continue
            return choice["message"]["content"].strip()

    if provider == "anthropic":
        key = os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY missing (.env). Note: Anthropic API bills per token.")
        r = requests.post(
            ANTHROPIC_URL,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={
                "model": model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout=timeout,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Anthropic API error {r.status_code}: {str(r.json())[:200]}")
        return "".join(b.get("text", "") for b in r.json().get("content", [])).strip()

    raise ValueError(f"Unknown AGENT_PROVIDER={provider!r} (use 'groq' or 'anthropic')")
