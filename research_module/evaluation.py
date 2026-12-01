"""Quantitative evaluation against reference labels (binary change / no change).

Precision = TP / (TP + FP)      Recall = TP / (TP + FN)
F1        = 2PR / (P + R)       FPR    = FP / (FP + TN)
Overall accuracy = (TP + TN) / total
"""
from __future__ import annotations

import numpy as np


def predicted_change(result: dict, count_uncertain: bool = False) -> np.ndarray:
    """Turn the multi-class verdict map into a binary change map."""
    verdict = result["classification_map"]
    change = verdict == 1
    if count_uncertain:
        change = change | (verdict == 3)
    return change


def confusion_counts(pred, truth, valid=None) -> dict:
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    valid = np.ones_like(pred, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    tp = int(np.sum(pred & truth & valid))
    fp = int(np.sum(pred & ~truth & valid))
    fn = int(np.sum(~pred & truth & valid))
    tn = int(np.sum(~pred & ~truth & valid))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict:
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "accuracy": accuracy, "false_positive_rate": fpr}


def evaluate(pred, truth, valid=None) -> dict:
    counts = confusion_counts(pred, truth, valid)
    return {**counts, **metrics_from_counts(**counts)}
