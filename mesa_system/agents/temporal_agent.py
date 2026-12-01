"""Temporal Agent: is the difference between the two dates substantial?

With only two acquisition dates it can say that the scene differs, but not how
long the change lasted or what caused it.
"""
import numpy as np

from data_engine.temporal_analysis import calculate_temporal_evidence
from .base_agent import InvestigatorAgent


class TemporalAgent(InvestigatorAgent):
    name = "Temporal Agent"
    emoji = "⏳"
    role = "Asks whether the difference between the two acquisition dates is substantial for each pixel."
    evidence_key = "temporal"
    stage = 1

    def investigate(self) -> dict:
        m = self.model
        score = calculate_temporal_evidence(m.t1, m.t2, self.cfg["temporal"]["k"])
        m.evidence.submit(self.name, "temporal", np.where(m.valid, score, 0.0),
                          "substantiality of the two-date difference")
        valid_scores = score[m.valid]
        return {
            "substantial_share": round(float((valid_scores >= 0.5).mean()), 4) if valid_scores.size else 0.0,
            "note": "two observations establish a difference only, not duration or cause",
        }
