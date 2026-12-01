"""Spatial Agent: are changed pixels part of a coherent connected region?"""
import numpy as np

from data_engine.spatial_analysis import analyze_spatial_components
from data_engine.spectral_analysis import calculate_cva
from .base_agent import InvestigatorAgent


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
        consistency, components = analyze_spatial_components(
            cva, k=sc["change_k"], component_scale=sc["component_scale"], valid=m.valid
        )
        self.components = components
        m.evidence.submit(self.name, "spatial", np.where(m.valid, consistency, 0.0),
                          "BFS connected-component support for changed pixels")
        valid_scores = consistency[m.valid]
        return {
            "graph_algorithm": "BFS connected components (4-connectivity)",
            "component_count": len(components),
            "largest_component": max((len(c) for c in components), default=0),
            "isolated_candidates": sum(1 for c in components if len(c) == 1),
            "mean_component_support": round(float(valid_scores.mean()), 4) if valid_scores.size else 0.0,
        }
