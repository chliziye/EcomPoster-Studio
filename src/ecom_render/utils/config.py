"""YAML configuration loader with recursive base_config inheritance."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_rel = cfg.pop("base_config", None)
    if base_rel:
        base_path = Path(base_rel)
        if not base_path.is_absolute():
            # Resolve relative to repo root (parent of configs/) or config directory
            candidate = path.parent.parent / base_rel
            base_path = candidate if candidate.exists() else (path.parent / base_rel)
        base_cfg = load_config(base_path)
        cfg = _deep_merge(base_cfg, cfg)
    return cfg
