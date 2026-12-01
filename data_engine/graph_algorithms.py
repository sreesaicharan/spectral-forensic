"""Grid-graph algorithms used for spatial evidence and path exploration.

Pixels are implicit graph nodes (``node = row * width + col``), so searches
generate neighbours on demand instead of allocating a large adjacency list.
Edges use four-connectivity. For weighted searches, high evidence is cheaper
to traverse: ``cost = 1.01 - mean(endpoint scores)``.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass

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


def _neighbors(node: int, height: int, width: int, valid: np.ndarray):
    row, col = divmod(node, width)
    for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0)):
        rr, cc = row + dr, col + dc
        if 0 <= rr < height and 0 <= cc < width and valid[rr, cc]:
            yield rr * width + cc


def bfs_connected_components(mask, valid=None) -> list[list[int]]:
    """Return four-connected components of true pixels using BFS."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    height, width = mask.shape
    allowed = np.ones(mask.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if allowed.shape != mask.shape:
        raise ValueError("valid mask must have the same shape as mask")
    active = mask & allowed
    flat_active = active.ravel()
    flat_valid = allowed
    seen = np.zeros(flat_active.size, dtype=bool)
    components: list[list[int]] = []

    for seed in np.flatnonzero(flat_active):
        if seen[seed]:
            continue
        seen[seed] = True
        queue = deque([int(seed)])
        component: list[int] = []
        while queue:
            node = queue.popleft()
            component.append(node)
            for nxt in _neighbors(node, height, width, flat_valid):
                if flat_active[nxt] and not seen[nxt]:
                    seen[nxt] = True
                    queue.append(nxt)
        components.append(component)
    return components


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
    flat_valid = valid

    if algo in {"BFS", "DFS"}:
        frontier = deque([start]) if algo == "BFS" else [start]
        visited.add(start)
        while frontier:
            node = frontier.popleft() if algo == "BFS" else frontier.pop()
            expanded += 1
            if node == goal:
                break
            nbrs = list(_neighbors(node, height, width, flat_valid))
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
        # Dijkstra/UCS use accumulated spectral-evidence edge cost. A* adds
        # Manhattan distance times the minimum possible edge cost (0.01), an
        # admissible heuristic for this four-connected grid.
        distance = {start: 0.0}
        heap: list[tuple[float, float, int]] = []

        def heuristic(node: int) -> float:
            if algo != "A*":
                return 0.0
            r1, c1 = divmod(node, width)
            r2, c2 = divmod(goal, width)
            return 0.01 * (abs(r1 - r2) + abs(c1 - c2))

        heapq.heappush(heap, (heuristic(start), 0.0, start))
        while heap:
            _, dist, node = heapq.heappop(heap)
            if node in visited or dist > distance.get(node, math.inf):
                continue
            visited.add(node)
            expanded += 1
            if node == goal:
                break
            for nxt in _neighbors(node, height, width, flat_valid):
                alt = dist + _edge_cost(scores, node, nxt)
                if alt < distance.get(nxt, math.inf):
                    distance[nxt] = alt
                    parent[nxt] = node
                    heapq.heappush(heap, (alt + heuristic(nxt), alt, nxt))
        path = _reconstruct(parent, start, goal)
        cost = float(distance[goal]) if path else math.inf

    return GraphSearchResult(algo, start, goal, path, cost, expanded, visited)
