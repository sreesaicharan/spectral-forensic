"""Discrete Wavelet Transform (DWT) evidence.

The change-magnitude map is split into
  low  : smooth, broad structure (approximation coefficients, rebuilt to full size)
  high : sharp, fine-scale detail (what is left after removing the low part)

IMPORTANT: high-frequency energy does NOT automatically mean noise. Real
field boundaries and small objects are also sharp. The Noise Agent only uses
this as one piece of evidence next to spatial consistency.
"""
from __future__ import annotations

import numpy as np
import pywt

from .preprocessing import EPS, normalize01, validate_pair
from .spectral_analysis import calculate_cva


def wavelet_components(change_map, wavelet: str = "haar", level: int = 2) -> dict:
    change = np.asarray(change_map, dtype=np.float64)
    if change.ndim != 2:
        raise ValueError(f"change_map must be 2-D, got shape {change.shape}.")
    h, w = change.shape
    max_level = pywt.dwt_max_level(min(h, w), pywt.Wavelet(wavelet).dec_len)
    level = max(1, min(int(level), max_level))

    coeffs = pywt.wavedec2(change, wavelet, mode="symmetric", level=level)
    low_only = [coeffs[0]] + [tuple(np.zeros_like(c) for c in detail) for detail in coeffs[1:]]
    low = pywt.waverec2(low_only, wavelet, mode="symmetric")[:h, :w]
    high = change - low
    low_energy, high_energy = low ** 2, high ** 2
    hf_ratio = high_energy / (low_energy + high_energy + EPS)
    return {"low": low, "high": high, "hf_ratio": hf_ratio, "level": level}


def calculate_wavelet_evidence(t1, t2, wavelet: str = "haar", level: int = 2) -> np.ndarray:
    """Broad-scale change support: the smooth (low-frequency) part of the change map, in [0, 1]."""
    validate_pair(t1, t2)
    cva = calculate_cva(t1, t2)
    comps = wavelet_components(cva, wavelet, level)
    return normalize01(np.abs(comps["low"]))
