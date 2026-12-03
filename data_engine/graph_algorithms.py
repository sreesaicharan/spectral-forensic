"""Grid-graph algorithms used for spatial evidence and path exploration.

Pixels are implicit graph nodes (``node = row * width + col``), so searches
generate neighbours on demand instead of allocating a large adjacency list.
Connectivity is 4 by default (8 is optional for component analysis). For
weighted searches, high evidence is cheaper to traverse:
``cost = 1.01 - mean(endpoint scores)``.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass
class GraphSearchResult:
    algorithm: str
    start: int
    goal: int
    path: list[int]
    cost: float
    expanded: int
    visited: set[int]


def _check_connectivity(connectivity: int) -> None:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")


def _neighbors(node: int, height: int, width: int, valid: np.ndarray, connectivity: int = 4):
    row, col = divmod(node, width)
    offsets = ((-1, 0), (0, -1), (0, 1), (1, 0))
    if connectivity == 8:
        offsets += ((-1, -1), (-1, 1), (1, -1), (1, 1))
    for dr, dc in offsets:
        rr, cc = row + dr, col + dc
        if 0 <= rr < height and 0 <= cc < width and valid[rr, cc]:
            yield rr * width + cc


def _prepare_mask(mask, valid):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    allowed = np.ones(mask.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if allowed.shape != mask.shape:
        raise ValueError("valid mask must have the same shape as mask")
    return mask, allowed


def _connected_components(mask, valid=None, connectivity: int = 4, algorithm: str = "BFS",
                          collect_stats: bool = False):
    mask, allowed = _prepare_mask(mask, valid)
    _check_connectivity(connectivity)
    if algorithm not in ("BFS", "DFS"):
        raise ValueError("algorithm must be BFS or DFS")
    height, width = mask.shape
    flat_active = (mask & allowed).ravel()
    seen = np.zeros(flat_active.size, dtype=bool)
    components: list[list[int]] = []
    edge_checks = 0
    peak_frontier = 0

    for seed in np.flatnonzero(flat_active):
        if seen[seed]:
            continue
        seen[seed] = True
        # BFS uses a deque (O(1) pops from the left); DFS uses a plain list as a stack.
        frontier = deque([int(seed)]) if algorithm == "BFS" else [int(seed)]
        peak_frontier = max(peak_frontier, len(frontier))
        component: list[int] = []
        while frontier:
            node = frontier.popleft() if algorithm == "BFS" else frontier.pop()
            component.append(node)
            for nxt in _neighbors(node, height, width, allowed, connectivity):
                edge_checks += 1
                if flat_active[nxt] and not seen[nxt]:
                    seen[nxt] = True
                    frontier.append(nxt)
            peak_frontier = max(peak_frontier, len(frontier))
        components.append(component)
    if collect_stats:
        return components, {"pixels_visited": int(seen.sum()), "edge_checks": edge_checks,
                            "peak_frontier": peak_frontier, "components": len(components)}
    return components


def bfs_connected_components(mask, valid=None, connectivity: int = 4) -> list[list[int]]:
    """Return connected true-pixel components using breadth-first search."""
    return _connected_components(mask, valid, connectivity, "BFS")


def dfs_connected_components(mask, valid=None, connectivity: int = 4) -> list[list[int]]:
    """Return connected true-pixel components using iterative depth-first search."""
    return _connected_components(mask, valid, connectivity, "DFS")


def component_visit_order(mask, valid, start: int, connectivity: int = 4,
                          algorithm: str = "BFS") -> list[int]:
    """Return traversal order within the component containing ``start``."""
    mask, allowed = _prepare_mask(mask, valid)
    _check_connectivity(connectivity)
    algo = algorithm.upper()
    if algo not in ("BFS", "DFS"):
        raise ValueError("algorithm must be BFS or DFS")
    h, w = mask.shape
    flat_active = (mask & allowed).ravel()
    if not 0 <= start < h * w or not flat_active[start]:
        return []
    frontier = deque([start]) if algo == "BFS" else [start]
    seen = {start}
    order: list[int] = []
    while frontier:
        node = frontier.popleft() if algo == "BFS" else frontier.pop()
        order.append(node)
        neighbours = list(_neighbors(node, h, w, allowed, connectivity))
        if algo == "DFS":
            neighbours.reverse()  # so the first neighbour is explored first
        for nxt in neighbours:
            if flat_active[nxt] and nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return order


def compare_component_traversal(mask, valid=None, connectivity: int = 4, repeats: int = 5):
    """Measure BFS/DFS component traversal; report median wall time separately."""
    report: dict = {}
    components: dict = {}
    for algorithm in ("BFS", "DFS"):
        times = []
        found, stats = [], {}
        for _ in range(max(1, int(repeats))):
            started = perf_counter()
            found, stats = _connected_components(mask, valid, connectivity, algorithm, True)
            times.append(perf_counter() - started)
        components[algorithm.lower()] = found
        report[algorithm.lower()] = {**stats, "median_seconds": float(np.median(times)),
                                     "repeats": len(times)}

    def grouping(comps):
        return {frozenset(c) for c in comps}

    report["same_grouping"] = grouping(components["bfs"]) == grouping(components["dfs"])
    return components, report


def _reconstruct(parent: dict[int, int], start: int, goal: int) -> list[int]:
    if start == goal:
        return [start]
    if goal not in parent:
        return []
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def _edge_cost(scores: np.ndarray, a: int, b: int) -> float:
    flat = scores.ravel()
    return max(0.01, 1.01 - 0.5 * (float(flat[a]) + float(flat[b])))


def search_grid(scores, valid, start: int, goal: int, algorithm: str) -> GraphSearchResult:
    """Search a valid-pixel grid with BFS, DFS, Dijkstra, UCS or A*."""
    scores = np.asarray(scores, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if scores.ndim != 2 or valid.shape != scores.shape:
        raise ValueError("scores and valid must be same-shaped 2-D arrays")
    height, width = scores.shape
    count = height * width
    if not (0 <= start < count and 0 <= goal < count):
        raise ValueError("start and goal must be valid flattened pixel IDs")
    if not valid.ravel()[start] or not valid.ravel()[goal]:
        raise ValueError("start and goal must refer to valid pixels")
    algo = algorithm.strip().upper()
    if algo not in {"BFS", "DFS", "DIJKSTRA", "UCS", "A*"}:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    parent: dict[int, int] = {}
    visited: set[int] = set()
    expanded = 0

    if algo in {"BFS", "DFS"}:
        frontier = deque([start]) if algo == "BFS" else [start]
        visited.add(start)
        while frontier:
            node = frontier.popleft() if algo == "BFS" else frontier.pop()
            expanded += 1
            if node == goal:
                break
            nbrs = list(_neighbors(node, height, width, valid))
            if algo == "DFS":
                nbrs.reverse()
            for nxt in nbrs:
                if nxt not in visited:
                    visited.add(nxt)
                    parent[nxt] = node
                    frontier.append(nxt)
        path = _reconstruct(parent, start, goal)
        cost = float(len(path) - 1) if path else math.inf
    else:
        # Dijkstra/UCS use accumulated evidence edge cost. A* adds Manhattan
        # distance times the minimum possible edge cost (0.01), an admissible
        # heuristic for this four-connected grid.
        distance = {start: 0.0}
        heap: list[tuple[float, float, int]] = []
        goal_r, goal_c = divmod(goal, width)

        def heuristic(node: int) -> float:
            if algo != "A*":
                return 0.0
            r, c = divmod(node, width)
            return 0.01 * (abs(r - goal_r) + abs(c - goal_c))

        heapq.heappush(heap, (heuristic(start), 0.0, start))
        while heap:
            _, dist, node = heapq.heappop(heap)
            if node in visited or dist > distance.get(node, math.inf):
                continue
            visited.add(node)
            expanded += 1
            if node == goal:
                break
            for nxt in _neighbors(node, height, width, valid):
                alt = dist + _edge_cost(scores, node, nxt)
                if alt < distance.get(nxt, math.inf):
                    distance[nxt] = alt
                    parent[nxt] = node
                    heapq.heappush(heap, (alt + heuristic(nxt), alt, nxt))
        path = _reconstruct(parent, start, goal)
        cost = float(distance[goal]) if path else math.inf

    return GraphSearchResult(algo, start, goal, path, cost, expanded, visited)