"""Synthetic hyperspectral scene with KNOWN ground truth.

Used for two things:
  * a demo that runs on any laptop with no download (the app's default)
  * controlled perturbation experiments, where the answer is known by construction

Every synthetic change is LABELLED as synthetic. It is not an environmental event.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage



def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def make_synthetic_pair(height: int = 120, width: int = 120, bands: int = 60, seed: int = 42):
    """Return (t1, t2, ground_truth, metadata)."""
    rng = np.random.default_rng(seed)
    wl = np.linspace(0.0, 1.0, bands)
    endmembers = np.stack([
        0.05 + 0.55 * np.exp(-0.5 * ((wl - 0.55) / 0.07) ** 2) + 0.35 * _sigmoid(25 * (wl - 0.72)),  # vegetation
        0.12 + 0.45 * wl,                                                                          # bare soil
        0.20 - 0.12 * wl,                                                                          # water-like
        0.30 + 0.15 * np.exp(-0.5 * ((wl - 0.25) / 0.12) ** 2),                                    # built-up
    ])

    raw = rng.random((height, width, 4))
    fields = np.stack([ndimage.gaussian_filter(raw[..., i], sigma=10) for i in range(4)], axis=-1)
    z = (fields - fields.mean(axis=(0, 1))) / fields.std(axis=(0, 1))
    abundance = np.exp(z)
    abundance /= abundance.sum(axis=-1, keepdims=True)

    base = np.einsum("hwe,eb->hwb", abundance, endmembers)

    rect = np.zeros((height, width), dtype=bool)
    rect[int(0.18 * height):int(0.38 * height), int(0.20 * width):int(0.42 * width)] = True
    yy, xx = np.mgrid[0:height, 0:width]
    disc = (yy - 0.70 * height) ** 2 + (xx - 0.70 * width) ** 2 <= (0.12 * min(height, width)) ** 2

    abundance2 = abundance.copy()
    abundance2[rect] = np.array([0.0, 1.0, 0.0, 0.0])   # vegetation -> bare soil
    abundance2[disc] = np.array([0.0, 0.0, 0.0, 1.0])   # -> built-up
    changed = rect | disc
    gain = 1.02  # mild illumination change: a nuisance, NOT a genuine change

    t1 = base + rng.normal(0.0, 0.004, base.shape)
    t2 = gain * np.einsum("hwe,eb->hwb", abundance2, endmembers) + rng.normal(0.0, 0.004, base.shape)
    gt = changed.astype(np.uint8)
    meta = {
        "name": "Demo scene (synthetic)",
        "sensor": "none: generated in code",
        "shape_height_width_bands": [height, width, bands],
        "total_pixels": int(height * width),
        "changed_pixels": int(changed.sum()),
        "class_counts": {"0": int((~changed).sum()), "1": int(changed.sum())},
        "description": "Two designed changes (vegetation to soil; a disc to built-up) plus a 2% illumination gain.",
        "is_synthetic": True,
    }
    return t1.astype(np.float32), t2.astype(np.float32), gt, meta


def ensure_demo_dataset(folder, config: dict | None = None) -> Path:
    """Write the synthetic scene to disk in the same layout as the processed Hermiston data."""
    from config import resolve_config
    import json

    cfg = resolve_config(config)
    folder = Path(folder)
    seed = cfg["random_seed"]
    if (folder / "hermiston_t1.npy").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    t1, t2, gt, meta = make_synthetic_pair(seed=seed)
    np.save(folder / "hermiston_t1.npy", t1)
    np.save(folder / "hermiston_t2.npy", t2)
    np.save(folder / "ground_truth.npy", gt)
    with open(folder / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return folder


def add_gaussian_noise(t2: np.ndarray, sigma_fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = float(np.std(t2)) * sigma_fraction
    return (t2 + rng.normal(0.0, scale, t2.shape)).astype(np.float32)


def add_impulse_noise(t2: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = t2.copy()
    mask = rng.random(t2.shape) < fraction
    low, high = float(t2.min()), float(t2.max())
    out[mask] = rng.choice([low, high], size=int(mask.sum()))
    return out.astype(np.float32)


def add_localized_modification(t2: np.ndarray, gt: np.ndarray, size_fraction: float,
                               band_scale: float, seed: int):
    """Plant a spectral modification inside an UNCHANGED area. Returns (t2_mod, known_mask)."""
    rng = np.random.default_rng(seed)
    h, w, bands = t2.shape
    size = max(4, int(size_fraction * min(h, w)))
    ramp = np.linspace(band_scale, 1.0, bands).astype(np.float32)
    for _ in range(2000):
        r = int(rng.integers(0, h - size))
        c = int(rng.integers(0, w - size))
        if gt[r:r + size, c:c + size].sum() == 0:
            mask = np.zeros((h, w), dtype=bool)
            mask[r:r + size, c:c + size] = True
            out = t2.copy()
            out[mask] = out[mask] * ramp
            return out.astype(np.float32), mask
    raise RuntimeError("Could not find an unchanged area for the localized modification.")
