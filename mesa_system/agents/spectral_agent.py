"""Spectral Agent: did the material's spectral signature change?"""
import numpy as np

from data_engine.spectral_analysis import calculate_cva, candidate_mask, fused_spectral_score
from .base_agent import InvestigatorAgent


class SpectralAgent(InvestigatorAgent):
    name = "Spectral Agent"
    emoji = "🌈"
    role = "Compares each pixel's spectrum across the two dates using SAM (direction) and CVA (magnitude)."
    evidence_key = "spectral"
    stage = 1

    def investigate(self) -> dict:
        m = self.model
        fused = fused_spectral_score(m.t1, m.t2, m.valid)
        cva = calculate_cva(m.t1, m.t2)
        candidates = candidate_mask(cva, self.cfg["spectral"]["candidate_k"], m.valid)
        m.evidence.submit(self.name, "spectral", fused, "fused SAM + CVA spectral difference")
        m.evidence.put_extra(self.name, "cva", np.where(m.valid, cva, 0.0), "raw change magnitude (CVA)")
        m.evidence.put_extra(self.name, "candidate", candidates, "candidate changed pixels")
        valid_scores = fused[m.valid]
        return {
            "candidate_pixels": int(candidates.sum()),
            "mean_spectral_score": round(float(valid_scores.mean()), 4) if valid_scores.size else 0.0,
        }
