"""The Mesa investigation model: the orchestration heart of the project.

Three-stage investigation (one round):
  Stage 1  Independent investigation : Spectral, Wavelet, Temporal, Spatial agents
  Stage 2  Evidence exchange          : Noise agent reads the shared record
  Stage 3  Collaborative decision     : Decision agent weighs everything

Integration contract (agreed by the team before coding):
    create_model(t1, t2, config=None)
    run_investigation(model)
    get_investigation_results(model)

Ground truth is NEVER an input to this module. It is used only in research_module.
"""
from __future__ import annotations

import mesa
import numpy as np
from mesa.datacollection import DataCollector

from config import resolve_config
from data_engine.preprocessing import preprocess_with_report
from mesa_system.agents import (
    DecisionAgent, NoiseAgent, SpatialAgent, SpectralAgent, TemporalAgent, WaveletAgent,
)
from mesa_system.evidence_manager import EVIDENCE_KEYS, EvidenceManager

SPECIALIST_CLASSES = (SpectralAgent, WaveletAgent, TemporalAgent, SpatialAgent, NoiseAgent)
CLASS_NAMES = {0: "No change", 1: "Genuine change", 2: "Noise-suspected", 3: "Uncertain / conflicting"}


def _verdict_count(model: "InvestigationModel", code: int) -> int:
    verdict = model.evidence.extra("classification")
    return 0 if verdict is None else int(np.sum(verdict == code))


class InvestigationModel(mesa.Model):
    def __init__(self, t1, t2, config: dict | None = None, seed: int | None = None):
        cfg = resolve_config(config)
        super().__init__(seed=cfg["random_seed"] if seed is None else seed)
        self.config = cfg

        self.t1, self.t2, self.valid, self.preprocessing_report = preprocess_with_report(
            t1, t2, cfg["preprocessing"]["drop_constant_bands"]
        )
        self.shape = self.valid.shape
        self.evidence = EvidenceManager(self.shape)

        enabled = set(cfg["enabled_agents"])
        known = {cls.evidence_key for cls in SPECIALIST_CLASSES}
        unknown = enabled - known
        if unknown:
            raise ValueError(f"Unknown agents in config: {sorted(unknown)}. Choose from {sorted(known)}.")
        specialists = [cls(self) for cls in SPECIALIST_CLASSES if cls.evidence_key in enabled]
        self.specialists = sorted(specialists, key=lambda agent: agent.stage)
        self.decision = DecisionAgent(self)

        self.datacollector = DataCollector(
            model_reporters={
                "channels_recorded": lambda mdl: len(mdl.evidence.available()),
                "genuine_pixels": lambda mdl: _verdict_count(mdl, 1),
                "noise_pixels": lambda mdl: _verdict_count(mdl, 2),
                "uncertain_pixels": lambda mdl: _verdict_count(mdl, 3),
            }
        )
        self.rounds_completed = 0

    def step(self) -> None:
        for agent in self.specialists:   # stage 1, then stage 2
            agent.step()
        self.decision.step()             # stage 3
        self.rounds_completed += 1
        self.datacollector.collect(self)


def create_model(t1, t2, config: dict | None = None) -> InvestigationModel:
    return InvestigationModel(t1, t2, config=config)


def run_investigation(model: InvestigationModel, rounds: int = 1) -> InvestigationModel:
    for _ in range(rounds):
        model.step()
    return model


def get_investigation_results(model: InvestigationModel) -> dict:
    if model.rounds_completed == 0:
        raise RuntimeError("Call run_investigation(model) before reading results.")
    ev = model.evidence
    zeros = np.zeros(model.shape, dtype=np.float32)

    results = {key: (ev.get(key) if ev.has(key) else zeros.copy()) for key in EVIDENCE_KEYS}
    results["final_score"] = ev.extra("final_score", zeros)
    results["classification_map"] = ev.extra("classification", np.zeros(model.shape, dtype=np.uint8))
    results["agreement"] = ev.extra("agreement", zeros)
    results["sam"] = ev.extra("sam", zeros)
    results["cva"] = ev.extra("cva", zeros)
    results["hf_ratio"] = ev.extra("hf_ratio", zeros)
    results["candidate"] = ev.extra("candidate", np.zeros(model.shape, dtype=bool))
    results["valid"] = model.valid
    results["t1"] = model.t1
    results["t2"] = model.t2
    results["available"] = ev.available()
    spatial_agent = next((a for a in model.specialists if a.evidence_key == "spatial"), None)
    results["spatial_components"] = getattr(spatial_agent, "components", [])
    results["class_names"] = CLASS_NAMES
    results["agent_reports"] = {a.name: a.report for a in model.specialists + [model.decision]}
    results["exchange_log"] = list(ev.log)
    results["preprocessing"] = model.preprocessing_report.as_dict()
    results["config_used"] = model.config
    return results


def run_full_investigation(t1, t2, config: dict | None = None) -> dict:
    """Convenience wrapper: create, run once, and return the results."""
    model = create_model(t1, t2, config)
    run_investigation(model)
    return get_investigation_results(model)
