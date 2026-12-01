"""Spectral Angle Mapper (SAM) and Change Vector Analysis (CVA).

SAM : theta = arccos( (a . b) / (|a| |b|) )   direction difference, radians
CVA : M     = sqrt( sum_i (b_i - a_i)^2 )      magnitude difference

SAM ignores brightness (it compares directions), CVA responds to brightness.
Combining them lets the system separate "a different material" from "the same
material, brighter or darker".
"""
from __future__ import annotations

import numpy as np

from .preprocessing import EPS, normalize01, validate_pair


def calculate_sam(t1, t2) -> np.ndarray:
    validate_pair(t1, t2)
    a = np.asarray(t1, dtype=np.float64)
    b = np.asarray(t2, dtype=np.float64)
    dot = np.einsum("ijk,ijk->ij", a, b)
    norm_prod = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
    usable = norm_prod > EPS
    cos = np.ones_like(dot)
    cos[usable] = dot[usable] / norm_prod[usable]
    angle = np.arccos(np.clip(cos, -1.0, 1.0))
    angle[~usable] = 0.0
    return angle.astype(np.float32)


def calculate_cva(t1, t2) -> np.ndarray:
    validate_pair(t1, t2)
    diff = np.asarray(t2, dtype=np.float64) - np.asarray(t1, dtype=np.float64)
    return np.sqrt(np.sum(diff ** 2, axis=2)).astype(np.float32)


def fused_spectral_score(t1, t2, valid=None) -> np.ndarray:
    """Equal-weight fusion of normalised SAM and CVA, in [0, 1]."""
    sam = calculate_sam(t1, t2)
    cva = calculate_cva(t1, t2)
    if valid is None:
        valid = np.ones(sam.shape, dtype=bool)
    score = 0.5 * normalize01(sam, valid) + 0.5 * normalize01(cva, valid)
    return np.where(valid, score, 0.0).astype(np.float32)


def candidate_mask(change_map, k: float, valid=None) -> np.ndarray:
    """Pixels whose change exceeds mean + k * std over valid pixels."""
    change = np.asarray(change_map, dtype=np.float64)
    if valid is None:
        valid = np.isfinite(change)
    valid = np.asarray(valid, dtype=bool)
    values = change[valid]
    if values.size == 0:
        return np.zeros(change.shape, dtype=bool)
    threshold = values.mean() + k * values.std()
    return (change >= threshold) & valid
