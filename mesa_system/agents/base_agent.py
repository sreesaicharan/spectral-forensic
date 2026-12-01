"""Base class shared by every investigator.

Each agent is a real Mesa agent (mesa.Agent). Mesa registers it with the model,
the model activates it in stage order, and the agent writes its findings to
the shared evidence record.
"""
from __future__ import annotations

import mesa


class InvestigatorAgent(mesa.Agent):
    name = "Investigator"
    emoji = "🔎"
    role = ""
    evidence_key: str | None = None
    stage = 1  # 1 = independent investigation, 2 = needs other evidence, 3 = decision

    def __init__(self, model):
        super().__init__(model)
        self.report: dict = {}

    @property
    def cfg(self) -> dict:
        return self.model.config

    def step(self) -> None:
        """Mesa activation: run the investigation and keep a short report."""
        self.report = dict(self.investigate() or {})

    def investigate(self) -> dict:
        raise NotImplementedError
