"""The six agents of the investigation: five evidence investigators and one decision maker."""
from .base_agent import InvestigatorAgent
from .spectral_agent import SpectralAgent
from .wavelet_agent import WaveletAgent
from .temporal_agent import TemporalAgent
from .spatial_agent import SpatialAgent
from .noise_agent import NoiseAgent
from .decision_agent import DecisionAgent

__all__ = [
    "InvestigatorAgent", "SpectralAgent", "WaveletAgent", "TemporalAgent",
    "SpatialAgent", "NoiseAgent", "DecisionAgent",
]
