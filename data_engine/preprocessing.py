"""Validation, cleaning and normalisation of bi-temporal hyperspectral cubes.

Shared conventions for the whole project:
  * hyperspectral cubes: NumPy arrays shaped (height, width, bands)
  * evidence maps:       NumPy arrays shaped (height, width), values in [0, 1]
  * ground truth:        separate (height, width) array, used ONLY for evaluation
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-12


class DataValidationError(ValueError):
    """Raised when inputs break the shared data contract."""


def validate_cube(cube, name: str = "cube") -> np.ndarray:
    if not isinstance(cube, np.ndarray):
        raise DataValidationError(f"{name} must be a NumPy array, got {type(cube).__name__}.")
    if cube.ndim != 3:
        raise DataValidationError(
            f"{name} must have shape (height, width, bands); got {cube.shape}."
        )
    if 0 in cube.shape:
        raise DataValidationError(f"{name} is empty: shape {cube.shape}.")
    return cube


def validate_pair(t1, t2) -> None:
    validate_cube(t1, "t1")
    validate_cube(t2, "t2")
    if t1.shape != t2.shape:
        raise DataValidationError(
            f"T1 {t1.shape} and T2 {t2.shape} must match exactly. Both scenes must "
            "cover the same footprint: misregistration can look like change."
        )


def validity_mask(t1, t2) -> np.ndarray:
    """True where both observations are finite and not all-zero."""
    validate_pair(t1, t2)
    finite = np.isfinite(t1).all(axis=2) & np.isfinite(t2).all(axis=2)
    nonzero = (np.nan_to_num(np.abs(t1)).sum(axis=2) > 0) & (
        np.nan_to_num(np.abs(t2)).sum(axis=2) > 0
    )
    return finite & nonzero


@dataclass
class PreprocessingReport:
    shape_in: tuple
    bands_in: int
    bands_kept: int
    nonfinite_values: int
    invalid_pixels: int
    scale: float

    def as_dict(self) -> dict:
        return asdict(self)


def preprocess_with_report(t1, t2, drop_constant_bands: bool = True):
    """Clean two cubes and return (t1, t2, valid_mask, report).

    Steps: validate shapes -> build valid-pixel mask -> replace NaN/inf ->
    drop bands that are constant in both dates -> divide both dates by one
    shared scale (so the two dates stay radiometrically comparable) ->
    zero out invalid pixels.
    """
    validate_pair(t1, t2)
    t1 = np.asarray(t1, dtype=np.float64)
    t2 = np.asarray(t2, dtype=np.float64)
    valid = validity_mask(t1, t2)
    nonfinite = int(np.count_nonzero(~np.isfinite(t1)) + np.count_nonzero(~np.isfinite(t2)))
    t1 = np.nan_to_num(t1, nan=0.0, posinf=0.0, neginf=0.0)
    t2 = np.nan_to_num(t2, nan=0.0, posinf=0.0, neginf=0.0)

    bands_in = t1.shape[2]
    if drop_constant_bands:
        flat1 = t1.reshape(-1, bands_in)
        flat2 = t2.reshape(-1, bands_in)
        constant = (flat1.std(axis=0) < EPS) & (flat2.std(axis=0) < EPS)
        keep = ~constant
        if not keep.any():
            raise DataValidationError("Every band is constant; there is nothing to analyse.")
        t1, t2 = t1[:, :, keep], t2[:, :, keep]

    reference = np.abs(t1[valid]) if valid.any() else np.abs(t1).reshape(-1, t1.shape[2])
    scale = float(np.percentile(reference, 99)) if reference.size else 1.0
    if scale < EPS:
        scale = 1.0
    t1 = (t1 / scale).astype(np.float32)
    t2 = (t2 / scale).astype(np.float32)
    t1[~valid] = 0.0
    t2[~valid] = 0.0

    report = PreprocessingReport(
        shape_in=(t1.shape[0], t1.shape[1], bands_in),
        bands_in=bands_in,
        bands_kept=int(t1.shape[2]),
        nonfinite_values=nonfinite,
        invalid_pixels=int((~valid).sum()),
        scale=scale,
    )
    return t1, t2, valid, report


def preprocess_data(t1, t2, drop_constant_bands: bool = True):
    """Contract function: return only the cleaned (t1, t2) pair."""
    t1c, t2c, _, _ = preprocess_with_report(t1, t2, drop_constant_bands)
    return t1c, t2c


def normalize01(x, valid=None, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Map values to [0, 1] using robust percentiles (clipped at both ends).

    Percentiles make the scaling resistant to a few extreme pixels, so one
    outlier cannot squash every other pixel toward zero.
    """
    x = np.asarray(x, dtype=np.float64)
    pool = x[valid] if valid is not None else x.ravel()
    pool = pool[np.isfinite(pool)]
    if pool.size == 0:
        return np.zeros(x.shape, dtype=np.float32)
    lo, hi = np.percentile(pool, [low_pct, high_pct])
    if hi - lo < EPS:
        return np.zeros(x.shape, dtype=np.float32)
    out = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)
