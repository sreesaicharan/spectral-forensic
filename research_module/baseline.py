"""Conventional baseline: SAM+CVA fused score with one global threshold.

No agents, no spatial context, no uncertainty. This is the comparison point
that shows what the multi-agent investigation adds.
"""
from data_engine.spectral_analysis import candidate_mask, fused_spectral_score


def run_baseline(t1, t2, valid, k: float = 2.0) -> dict:
    score = fused_spectral_score(t1, t2, valid)
    change_map = candidate_mask(score, k, valid)
    return {"change_map": change_map, "score": score, "k": k}
