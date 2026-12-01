"""Temporal evidence from two acquisition dates.

Two observations can only tell us that the scene differs between two dates.
They cannot tell us how long the change lasted or what caused it, so this
score is deliberately modest: a logistic function of how far each pixel's
change lies above the scene-wide distribution.

    z = (d - mean(d)) / std(d)      T = 1 / (1 + exp(-(z - k)))
"""
from __future__ import annotations

import numpy as np

from .preprocessing import EPS, validate_pair
from .spectral_analysis import calculate_cva


def calculate_temporal_evidence(t1, t2, k: float = 1.0) -> np.ndarray:
    validate_pair(t1, t2)
    d = calculate_cva(t1, t2).astype(np.float64)
    mu, sigma = d.mean(), d.std()
    z = (d - mu) / max(sigma, EPS)
    score = 1.0 / (1.0 + np.exp(-(z - k)))
    return score.astype(np.float32)
