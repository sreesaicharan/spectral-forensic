"""Wavelet Agent: is the change broad and structural, or fine and sharp?"""
import numpy as np

from data_engine.wavelet_analysis import calculate_wavelet_evidence, wavelet_components
from data_engine.spectral_analysis import calculate_cva
from .base_agent import InvestigatorAgent


class WaveletAgent(InvestigatorAgent):
    name = "Wavelet Agent"
    emoji = "🌊"
    role = "Splits the change into smooth (broad) and sharp (fine-scale) parts with a discrete wavelet transform."
    evidence_key = "wavelet"
    stage = 1

    def investigate(self) -> dict:
        m = self.model
        wc = self.cfg["wavelet"]
        evidence = calculate_wavelet_evidence(m.t1, m.t2, wc["name"], wc["level"])
        comps = wavelet_components(calculate_cva(m.t1, m.t2), wc["name"], wc["level"])
        m.evidence.submit(self.name, "wavelet", np.where(m.valid, evidence, 0.0),
                          "broad-scale (low-frequency) change support")
        m.evidence.put_extra(self.name, "hf_ratio", np.where(m.valid, comps["hf_ratio"], 0.0),
                             "share of fine-scale energy (high-frequency ratio)")
        valid_hf = comps["hf_ratio"][m.valid]
        return {
            "wavelet": wc["name"],
            "levels": comps["level"],
            "mean_high_frequency_share": round(float(valid_hf.mean()), 4) if valid_hf.size else 0.0,
        }
