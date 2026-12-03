"""Graph-based spatial coherence evidence.

Candidate changes are grouped by BFS/DFS connected components. Pixels in a
larger connected change region receive stronger spatial support; isolated
candidate pixels receive zero support.

Two scoring families share one candidate mask so they can be compared fairly:

* local neighbourhood: fraction of a pixel's neighbours that are candidates
* connected component: ``1 - exp(-(size - 1) / scale)`` of the pixel's region

Both accept a ``connectivity`` (4 or 8) so the *neighbour rule* can be held
equal and only the *scoring idea* differs.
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


def local_neighbourhood_scores(candidates, valid=None, connectivity: int = 8):
    """Score candidates by the fraction of candidate neighbours around them.

    ``connectivity=8`` uses the 3x3 window (denominator 8); ``connectivity=4``
    uses up/down/left/right only (denominator 4). Borders and invalid
    neighbours count as non-candidates, and non-candidate centres score zero.
    """
    candidates = np.asarray(candidates, dtype=bool)
    if candidates.ndim != 2:
        raise ValueError("candidates must be a 2-D array")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    valid = np.ones(candidates.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != candidates.shape:
        raise ValueError("valid mask must have the same shape as candidates")
    if connectivity == 8:
        kernel = np.ones((3, 3), dtype=np.float32)
    else:
        kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)
    kernel[1, 1] = 0.0
    neighbour_count = ndimage.convolve((candidates & valid).astype(np.float32), kernel,
                                       mode="constant", cval=0.0)
    return np.where(candidates & valid, neighbour_count / float(connectivity), 0.0).astype(np.float32)


def analyze_local_neighbourhood(change_map, k: float = 1.0, valid=None, connectivity: int = 8) -> np.ndarray:
    """Score a change map with the same threshold contract as component analysis."""
    candidates = candidate_mask(change_map, k, valid)
    return local_neighbourhood_scores(candidates, valid, connectivity)


def analyze_spatial_components(
    change_map, k: float = 1.0, component_scale: float = 8.0, valid=None,
    algorithm: str = "BFS", connectivity: int = 4,
) -> tuple[np.ndarray, list[list[int]]]:
    """Return component-based spatial scores and the connected components.

    A candidate is a valid pixel whose change magnitude is strictly above
    ``mean + k * std``. Its score is ``1 - exp(-(component_size - 1) /
    component_scale)``; singletons score zero and larger connected regions
    receive progressively more support.
    """
    change = np.asarray(change_map, dtype=np.float64)
    if change.ndim != 2:
        raise ValueError(f"change_map must be 2-D, got shape {change.shape}.")
    if component_scale <= 0:
        raise ValueError("component_scale must be positive")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    valid = np.isfinite(change) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != change.shape:
        raise ValueError("valid mask must have the same shape as change_map")

    result = np.zeros(change.shape, dtype=np.float32)
    candidates = candidate_mask(change, k, valid)
    if not candidates.any():
        return result, []
    algo = algorithm.upper()
    if algo == "BFS":
        components = bfs_connected_components(candidates, valid, connectivity)
    elif algo == "DFS":
        components = dfs_connected_components(candidates, valid, connectivity)
    else:
        raise ValueError("algorithm must be BFS or DFS")
    flat_result = result.ravel()
    for component in components:
        flat_result[component] = np.float32(1.0 - np.exp(-(len(component) - 1) / float(component_scale)))
    return result, components


def compare_spatial_methods(change_map, k: float = 1.0, component_scale: float = 8.0,
                            valid=None, connectivity: int = 4, repeats: int = 5,
                            local_connectivity: int | None = None):
    """Return common candidates, local/BFS/DFS maps, groupings, and traversal costs.

    ``local_connectivity`` defaults to 8 (the original 3x3 window). Pass the
    same value as ``connectivity`` to hold the neighbour rule equal.
    """
    change = np.asarray(change_map, dtype=np.float64)
    candidates = candidate_mask(change, k, valid)
    local = local_neighbourhood_scores(candidates, valid, 8 if local_connectivity is None else local_connectivity)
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


def summarize_comparison(comparison: dict) -> dict:
    """Condense a comparison into a few numbers a person can read at a glance."""
    candidates = comparison["candidates"]
    local = comparison["local_score"]
    comp = comparison["bfs_score"]
    n = int(candidates.sum())
    sizes = [len(c) for c in comparison["bfs_components"]]
    if n:
        diff = comp[candidates] - local[candidates]
        eps = 1e-6
        summary = {
            "local_mean": float(local[candidates].mean()),
            "component_mean": float(comp[candidates].mean()),
            "component_higher": int((diff > eps).sum()),
            "local_higher": int((diff < -eps).sum()),
            "same": int((np.abs(diff) <= eps).sum()),
        }
    else:
        summary = {"local_mean": 0.0, "component_mean": 0.0,
                   "component_higher": 0, "local_higher": 0, "same": 0}
    summary.update({
        "candidates": n,
        "regions": len(sizes),
        "isolated": sum(1 for s in sizes if s == 1),
        "largest": max(sizes, default=0),
    })
    return summary


def calculate_spatial_evidence(
    change_map, k: float = 1.0, component_scale: float = 8.0, valid=None,
) -> np.ndarray:
    """Score spatial support from connected components of high-change pixels."""
    score, _ = analyze_spatial_components(change_map, k, component_scale, valid)
    return score