"""Config loader. Single source of truth = config/config.yaml.

Usage:
    from airsentinel.config import load_config
    cfg = load_config()
    cfg["forecast"]["horizons_h"]  -> [24, 48, 72]
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# repo root = three levels up from this file (src/airsentinel/config.py)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load the YAML config as a plain dict."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config not found at {cfg_path}. Expected config/config.yaml at repo root."
        )
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_repo_root"] = str(REPO_ROOT)
    return cfg


def resolve_path(cfg: dict[str, Any], relative: str) -> Path:
    """Resolve a config-relative path against the repo root and ensure parent exists."""
    p = REPO_ROOT / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
