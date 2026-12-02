"""Module 1: dataset handling and the mathematical evidence engine.

No Mesa code lives here. The functions are plain NumPy/SciPy/PyWavelets so
they can be tested on their own.
"""
from .spatial_analysis import (
    analyze_local_neighbourhood,
    analyze_spatial_components,
    candidate_mask,
    compare_spatial_methods,
    local_neighbourhood_scores,
)

__all__ = [
    "analyze_local_neighbourhood",
    "analyze_spatial_components",
    "candidate_mask",
    "compare_spatial_methods",
    "local_neighbourhood_scores",
]
