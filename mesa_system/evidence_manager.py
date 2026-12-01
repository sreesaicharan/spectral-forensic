"""The shared investigation record.

Every specialist agent writes its evidence map here. The Decision Agent reads
the completed record. Keeping one shared place makes the system easy to audit:
every number that influenced the final decision is stored and logged.
"""
from __future__ import annotations

import numpy as np

from data_engine.preprocessing import DataValidationError

EVIDENCE_KEYS = ("spectral", "wavelet", "temporal", "spatial", "noise")


class EvidenceManager:
    def __init__(self, shape: tuple):
        if len(shape) != 2:
            raise DataValidationError(f"Evidence maps must be 2-D (height, width); got {shape}.")
        self.shape = tuple(shape)
        self._maps: dict[str, np.ndarray] = {}
        self._extras: dict[str, np.ndarray] = {}
        self.log: list[dict] = []

    def submit(self, agent: str, key: str, array, meaning: str) -> None:
        """Store a normalised evidence map in [0, 1]."""
        if key not in EVIDENCE_KEYS:
            raise KeyError(f"Unknown evidence key '{key}'. Allowed: {EVIDENCE_KEYS}.")
        arr = np.asarray(array, dtype=np.float32)
        if arr.shape != self.shape:
            raise DataValidationError(f"{agent} produced shape {arr.shape}; expected {self.shape}.")
        if not np.all(np.isfinite(arr)):
            raise DataValidationError(f"{agent} produced non-finite values in '{key}'.")
        if arr.min() < -1e-6 or arr.max() > 1 + 1e-6:
            raise DataValidationError(f"{agent} must normalise '{key}' to [0, 1].")
        self._maps[key] = np.clip(arr, 0.0, 1.0)
        self.log.append({
            "agent": agent, "evidence": key, "meaning": meaning,
            "mean": round(float(arr.mean()), 4), "max": round(float(arr.max()), 4),
        })

    def put_extra(self, agent: str, name: str, array, meaning: str = "") -> None:
        """Store auxiliary maps (raw SAM/CVA, candidate mask, final score...)."""
        arr = np.asarray(array)
        if arr.shape != self.shape:
            raise DataValidationError(f"{agent} produced shape {arr.shape} for '{name}'.")
        self._extras[name] = arr
        if meaning:
            self.log.append({"agent": agent, "evidence": name, "meaning": meaning,
                             "mean": round(float(np.mean(arr)), 4), "max": round(float(np.max(arr)), 4)})

    def has(self, key: str) -> bool:
        return key in self._maps

    def get(self, key: str) -> np.ndarray:
        if key not in self._maps:
            raise KeyError(f"'{key}' evidence has not been submitted yet.")
        return self._maps[key]

    def extra(self, name: str, default=None):
        return self._extras.get(name, default)

    def available(self) -> list[str]:
        return [k for k in EVIDENCE_KEYS if k in self._maps]
