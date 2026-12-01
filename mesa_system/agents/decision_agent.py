"""Decision Agent: combines all evidence and reports a verdict per candidate pixel.

Genuine-change support (weighted, interpretable, no machine learning):

    G = 0.30 S + 0.20 W + 0.20 T + 0.20 P + 0.10 (1 - N)

S spectral, W wavelet, T temporal, P spatial consistency, N noise suspicion.
Weights are proposed starting values and are renormalised over whichever
agents are enabled (this is what makes the ablation study possible).

Verdicts for candidate pixels:
  2  noise-suspected          high noise suspicion AND weak spatial support
  1  genuine change           G >= genuine_min and the agents agree
  3  uncertain / conflicting  the agents disagree, or G is in the middle band
  0  no change                weak evidence and no disagreement
Pixels outside the candidate set are 0 (no change).

G is an evidence support score, NOT a calibrated probability.
"""
import numpy as np

from .base_agent import InvestigatorAgent

VERDICTS = {0: "no change", 1: "genuine change", 2: "noise-suspected", 3: "uncertain / conflicting"}


class DecisionAgent(InvestigatorAgent):
    name = "Decision Agent"
    emoji = "⚖️"
    role = "Weighs every piece of evidence, checks whether the agents agree, and gives a verdict or 'uncertain'."
    evidence_key = None
    stage = 3

    def investigate(self) -> dict:
        m = self.model
        ev = m.evidence
        cfg = self.cfg["decision"]
        weights = cfg["weights"]

        terms = []
        for key in ("spectral", "wavelet", "temporal", "spatial"):
            if ev.has(key):
                terms.append((key, weights[key], ev.get(key)))
        if ev.has("noise"):
            terms.append(("noise_inverse", weights["noise"], 1.0 - ev.get("noise")))
        if not terms:
            raise RuntimeError("Decision Agent received no evidence.")

        total_weight = sum(w for _, w, _ in terms)
        support = sum(w * v for _, w, v in terms) / total_weight
        stack = np.stack([v for _, _, v in terms])
        disagreement = stack.std(axis=0)
        agreement = 1.0 - np.clip(disagreement / 0.5, 0.0, 1.0)

        candidates = ev.extra("candidate", np.ones(m.shape, dtype=bool)) & m.valid

        noisy = np.zeros(m.shape, dtype=bool)
        if ev.has("noise"):
            noisy = ev.get("noise") >= cfg["noise_high"]
            if ev.has("spatial"):
                noisy &= ev.get("spatial") < cfg["strong_spatial"]

        disputed = disagreement > cfg["conflict_max"]
        genuine = (support >= cfg["genuine_min"]) & ~disputed
        uncertain = disputed | (support >= cfg["uncertain_min"])

        verdict = np.zeros(m.shape, dtype=np.uint8)
        verdict[candidates & noisy] = 2
        verdict[candidates & ~noisy & genuine] = 1
        verdict[candidates & ~noisy & ~genuine & uncertain] = 3

        support = np.where(m.valid, support, 0.0).astype(np.float32)
        ev.put_extra(self.name, "final_score", support, "genuine-change support score G")
        ev.put_extra(self.name, "classification", verdict, "verdict map (0-3)")
        ev.put_extra(self.name, "agreement", np.where(m.valid, agreement, 0.0).astype(np.float32),
                     "agreement between agents (1 = all agree)")

        counts = {VERDICTS[c]: int(np.sum(verdict == c)) for c in VERDICTS}
        return {"evidence_used": [t[0] for t in terms], "verdict_counts": counts}
