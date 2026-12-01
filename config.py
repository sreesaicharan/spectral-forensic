"""Project-wide configuration.

Every threshold here is a *proposed starting value* from the team's research
plan. None of them were tuned on the ground-truth labels, so the evaluation
stays independent (see README, section "Parameters").
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    "random_seed": 42,
    "dataset": {
        "processed_dir": "dataset/processed",
        "raw_dir": "dataset/raw/hermiston",
        "demo_dir": "dataset/demo",
        "expected_bands": 242,
        "mat_keys": None,
    },
    "preprocessing": {"drop_constant_bands": True},
    "spectral": {"candidate_k": 1.5},
    "wavelet": {"name": "haar", "level": 2},
    "temporal": {"k": 1.0},
    "spatial": {"change_k": 1.0, "component_scale": 8.0},
    "decision": {
        "weights": {"spectral": 0.30, "wavelet": 0.20, "temporal": 0.20,
                    "spatial": 0.20, "noise": 0.10},
        "genuine_min": 0.45,
        "uncertain_min": 0.30,
        "noise_high": 0.60,
        "strong_spatial": 0.50,
        "conflict_max": 0.30,
        "count_uncertain_as_change": False,
    },
    "baseline": {"k": 2.0},
    "enabled_agents": ["spectral", "wavelet", "temporal", "spatial", "noise"],
    "display_bands_fraction": [0.8, 0.5, 0.2],
    "experiments": {
        "gaussian_sigma_fraction": 0.05,
        "impulse_fraction": 0.01,
        "modification_size_fraction": 0.2,
        "modification_band_scale": 0.5,
    },
}


def _deep_merge(base: dict, override: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_config(config: dict | None = None) -> dict:
    """Merge a (possibly partial) config dictionary over the defaults."""
    return _deep_merge(DEFAULT_CONFIG, config)


def load_config(path: str | Path | None = None) -> dict:
    """Read config.json (if present) and merge it over the defaults."""
    path = Path(path) if path else ROOT / "config.json"
    if not path.exists():
        return resolve_config()
    with open(path, encoding="utf-8") as fh:
        return resolve_config(json.load(fh))
