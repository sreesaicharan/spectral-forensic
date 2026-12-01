"""Agent ablation: remove components one level at a time to test whether each one earns its place."""
from __future__ import annotations

import copy
from collections import OrderedDict

from config import resolve_config
from mesa_system.investigation_model import run_full_investigation

ABLATIONS = OrderedDict([
    ("A", ("Spectral only", ["spectral"])),
    ("B", ("Spectral + Wavelet", ["spectral", "wavelet"])),
    ("C", ("Spectral + Wavelet + Spatial", ["spectral", "wavelet", "spatial"])),
    ("D", ("Full system (5 agents + Decision)", ["spectral", "wavelet", "temporal", "spatial", "noise"])),
])


def config_for(base: dict | None, agents: list[str]) -> dict:
    cfg = copy.deepcopy(resolve_config(base))
    cfg["enabled_agents"] = list(agents)
    return cfg


def run_ablation(t1, t2, truth, config: dict | None = None) -> list[dict]:
    """Return one evaluation row per ablation level (ground truth used only here)."""
    from research_module.evaluation import evaluate, predicted_change

    cfg = resolve_config(config)
    rows = []
    for code, (label, agents) in ABLATIONS.items():
        result = run_full_investigation(t1, t2, config_for(cfg, agents))
        pred = predicted_change(result, cfg["decision"]["count_uncertain_as_change"])
        metrics = evaluate(pred, truth, result["valid"])
        rows.append({"level": code, "configuration": label, **metrics})
    return rows
