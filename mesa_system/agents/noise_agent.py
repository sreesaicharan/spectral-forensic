"""Noise Investigation Agent: could this change be a disturbance rather than real change?

It looks at four independent clues and averages them into a noise suspicion
score N in [0, 1] (high = more likely noise):
  1. isolation          : the pixel is not supported by its neighbours
  2. fine-scale share   : the change is dominated by sharp, high-frequency detail
  3. local inconsistency: the pixel differs from its own neighbourhood
  4. weak spectral case : the spectral evidence is low

It cannot identify every atmospheric or sensor disturbance. Without extra
sensor metadata or reference observations, some causes stay indistinguishable.
"""
import numpy as np
from scipy import ndimage

from data_engine.preprocessing import normalize01
from .base_agent import InvestigatorAgent


class NoiseAgent(InvestigatorAgent):
    name = "Noise Agent"
    emoji = "📡"
    role = "Looks for signs that a change is a disturbance: isolated, sharp, locally inconsistent or weakly supported."
    evidence_key = "noise"
    stage = 2

    def investigate(self) -> dict:
        m = self.model
        ev = m.evidence
        terms, used = [], []
        if ev.has("spatial"):
            terms.append(1.0 - ev.get("spatial"))
            used.append("isolation")
        hf = ev.extra("hf_ratio")
        if hf is not None:
            terms.append(np.asarray(hf, dtype=np.float32))
            used.append("fine-scale share")
        cva = ev.extra("cva")
        if cva is not None:
            local = np.abs(cva - ndimage.uniform_filter(cva, size=3, mode="nearest"))
            terms.append(normalize01(local, m.valid))
            used.append("local inconsistency")
        if ev.has("spectral"):
            terms.append(1.0 - ev.get("spectral"))
            used.append("weak spectral case")
        if not terms:
            raise RuntimeError("Noise Agent needs at least one of: spatial, wavelet, spectral evidence.")

        suspicion = np.mean(np.stack(terms), axis=0)
        suspicion = np.where(m.valid, suspicion, 0.0)
        ev.submit(self.name, "noise", suspicion, "noise suspicion (high = more likely disturbance)")
        return {"clues_used": used}
