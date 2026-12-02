"""Graph-based spatial coherence evidence.

Candidate changes are grouped by four-connected BFS components. Pixels in a
larger connected change region receive stronger spatial support; isolated
candidate pixels receive zero support. This replaces the prior local-window
neighbor fraction with an explicit graph connectivity measure.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .graph_algorithms import bfs_connected_components, compare_component_traversal, dfs_connected_components


def candidate_mask(change_map, k: float = 1.0, valid=None):
    """Build the shared candidate mask using mean + k standard deviations."""
    change = np.asarray(change_map, dtype=np.float64)
    if change.ndim != 2:
        raise ValueError(f"change_map must be 2-D, got shape {change.shape}.")
    valid = np.isfinite(change) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != change.shape:
        raise ValueError("valid mask must have the same shape as change_map")
    values = change[valid & np.isfinite(change)]
    if values.size == 0 or float(values.std()) <= 1e-12:
        return np.zeros(change.shape, dtype=bool)
    return (change > values.mean() + k * values.std()) & valid & np.isfinite(change)


def local_neighbourhood_scores(candidates, valid=None):
    """Score candidates by fraction of candidate pixels in their 8-neighbour window.

    Denominator is always 8: borders and invalid neighbours count as non-candidates.
    Non-candidate centre pixels receive zero.
    """
    candidates = np.asarray(candidates, dtype=bool)
    if candidates.ndim != 2:
        raise ValueError("candidates must be a 2-D array")
    valid = np.ones(candidates.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != candidates.shape:
        raise ValueError("valid mask must have the same shape as candidates")
    kernel = np.ones((3, 3), dtype=np.float32)
    kernel[1, 1] = 0.0
    neighbour_count = ndimage.convolve((candidates & valid).astype(np.float32), kernel,
                                       mode="constant", cval=0.0)
    return np.where(candidates & valid, neighbour_count / 8.0, 0.0).astype(np.float32)


def analyze_local_neighbourhood(change_map, k: float = 1.0, valid=None) -> np.ndarray:
    """Score a change map with the same threshold contract as component analysis."""
    candidates = candidate_mask(change_map, k, valid)
    return local_neighbourhood_scores(candidates, valid)


def analyze_spatial_components(
    change_map, k: float = 1.0, component_scale: float = 8.0, valid=None,
    algorithm: str = "BFS", connectivity: int = 4,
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

    result = np.zeros(change.shape, dtype=np.float32)
    candidates = candidate_mask(change, k, valid)
    if not candidates.any():
        return result, []
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if algorithm.upper() == "BFS":
        components = bfs_connected_components(candidates, valid, connectivity)
    elif algorithm.upper() == "DFS":
        components = dfs_connected_components(candidates, valid, connectivity)
    else:
        raise ValueError("algorithm must be BFS or DFS")
    for component in components:
        score = 1.0 - np.exp(-(len(component) - 1) / float(component_scale))
        flat_result = result.ravel()
        flat_result[component] = np.float32(score)
    return result, components


def compare_spatial_methods(change_map, k: float = 1.0, component_scale: float = 8.0,
                            valid=None, connectivity: int = 4, repeats: int = 5):
    """Return common candidates, local/BFS/DFS maps, groupings, and traversal costs."""
    change = np.asarray(change_map, dtype=np.float64)
    candidates = candidate_mask(change, k, valid)
    local = local_neighbourhood_scores(candidates, valid)
    bfs_score, bfs_components = analyze_spatial_components(
        change, k, component_scale, valid, algorithm="BFS", connectivity=connectivity
    )
    dfs_score, dfs_components = analyze_spatial_components(
        change, k, component_scale, valid, algorithm="DFS", connectivity=connectivity
    )
    _, traversal = compare_component_traversal(candidates, valid, connectivity, repeats)
    return {"candidates": candidates, "local_score": local,
            "bfs_score": bfs_score, "dfs_score": dfs_score,
            "bfs_components": bfs_components, "dfs_components": dfs_components,
            "same_grouping": traversal["same_grouping"], "traversal": traversal}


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
