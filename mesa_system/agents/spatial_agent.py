"""Spatial Agent: are changed pixels part of a coherent connected region?"""
import numpy as np

from data_engine.spatial_analysis import analyze_spatial_components, candidate_mask, local_neighbourhood_scores
from data_engine.spectral_analysis import calculate_cva
from .base_agent import InvestigatorAgent

VALID_METHODS = ("bfs", "dfs", "neighborhood")


class SpatialAgent(InvestigatorAgent):
    name = "Spatial Agent"
    emoji = "🧩"
    role = "Uses graph connectivity to find change clusters. Isolated candidates score low."
    evidence_key = "spatial"
    stage = 1

    def investigate(self) -> dict:
        m = self.model
        sc = self.cfg["spatial"]
        cva = calculate_cva(m.t1, m.t2)
        method = str(sc.get("method", "bfs")).lower()
        connectivity = sc.get("connectivity", 4)
        if method not in VALID_METHODS:
            raise ValueError("spatial.method must be 'bfs', 'dfs', or 'neighborhood'")

        if method == "neighborhood":
            candidates = candidate_mask(cva, sc["change_k"], m.valid)
            consistency = local_neighbourhood_scores(candidates, m.valid)
            # Components are still reported so the Graph Explorer can draw clusters.
            _, components = analyze_spatial_components(
                cva, k=sc["change_k"], component_scale=sc["component_scale"],
                valid=m.valid, connectivity=connectivity,
            )
        else:
            consistency, components = analyze_spatial_components(
                cva, k=sc["change_k"], component_scale=sc["component_scale"],
                valid=m.valid, algorithm=method.upper(), connectivity=connectivity,
            )

        self.components = components
        label = "3x3 neighbourhood fraction" if method == "neighborhood" else f"{method.upper()} connected components"
        m.evidence.submit(self.name, "spatial", np.where(m.valid, consistency, 0.0),
                          f"{label}: spatial support for candidate pixels")
        valid_scores = consistency[m.valid]
        return {
            "spatial_method": method,
            "graph_algorithm": label,
            "component_count": len(components),
            "largest_component": max((len(c) for c in components), default=0),
            "isolated_candidates": sum(1 for c in components if len(c) == 1),
            "mean_component_support": round(float(valid_scores.mean()), 4) if valid_scores.size else 0.0,
        }