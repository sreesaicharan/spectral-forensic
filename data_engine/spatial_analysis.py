"""Graph-based spatial coherence evidence.

Candidate changes are grouped by four-connected BFS components. Pixels in a
larger connected change region receive stronger spatial support; isolated
candidate pixels receive zero support. This replaces the prior local-window
neighbor fraction with an explicit graph connectivity measure.
"""
from __future__ import annotations

import numpy as np

from .graph_algorithms import bfs_connected_components


def analyze_spatial_components(
    change_map, k: float = 1.0, component_scale: float = 8.0, valid=None,
) -> tuple[np.ndarray, list[list[int]]]:
    """Return component-based spatial scores and the BFS components.

    A candidate is a valid pixel whose change magnitude is strictly above
    ``mean + k * std``. Its score is ``1 - exp(-(component_size - 1) /
    component_scale)``; thus singletons score zero and larger connected
    regions receive progressively more support.
    """
    change = np.asarray(change_map, dtype=np.float64)
    if change.ndim != 2:
        raise ValueError(f"change_map must be 2-D, got shape {change.shape}.")
    if component_scale <= 0:
        raise ValueError("component_scale must be positive")
    valid = np.isfinite(change) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != change.shape:
        raise ValueError("valid mask must have the same shape as change_map")

    values = change[valid & np.isfinite(change)]
    result = np.zeros(change.shape, dtype=np.float32)
    if values.size == 0:
        return result, []
    threshold = float(values.mean() + k * values.std())
    # A flat image has no above-background change candidates.
    if float(values.std()) <= 1e-12:
        return result, []
    candidates = (change > threshold) & valid & np.isfinite(change)
    components = bfs_connected_components(candidates, valid)
    for component in components:
        score = 1.0 - np.exp(-(len(component) - 1) / float(component_scale))
        flat_result = result.ravel()
        flat_result[component] = np.float32(score)
    return result, components


def calculate_spatial_evidence(
    change_map, k: float = 1.0, component_scale: float = 8.0, valid=None,
) -> np.ndarray:
    """Score spatial support from connected components of high-change pixels.

    A candidate is a valid pixel whose change magnitude is strictly above
    ``mean + k * std``. Its score rises with the size of its four-connected
    component; isolated candidate pixels receive zero support.
    """
    score, _ = analyze_spatial_components(change_map, k, component_scale, valid)
    return score
