"""Tests for every module. Run with:  python -m pytest -q   (or: python tests/test_pipeline.py)

They use small synthetic arrays, so they work without the Hermiston download.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import resolve_config  # noqa: E402
from data_engine.preprocessing import DataValidationError, normalize01, preprocess_with_report  # noqa: E402
from data_engine.spectral_analysis import calculate_cva, calculate_sam  # noqa: E402
from data_engine.spatial_analysis import calculate_spatial_evidence  # noqa: E402
from data_engine.wavelet_analysis import wavelet_components  # noqa: E402
from data_engine.temporal_analysis import calculate_temporal_evidence  # noqa: E402
from mesa_system.investigation_model import (  # noqa: E402
    create_model, get_investigation_results, run_investigation, run_full_investigation,
)
from research_module.ablation import run_ablation  # noqa: E402
from research_module.evaluation import evaluate, predicted_change  # noqa: E402
from research_module.synthetic_generator import make_synthetic_pair  # noqa: E402
import mesa_system.investigation_model as im  # noqa: E402


def test_sam_identical_and_orthogonal():
    a = np.random.default_rng(0).random((4, 4, 5))
    assert np.allclose(calculate_sam(a, a), 0, atol=1e-3)
    x = np.zeros((2, 2, 2)); y = np.zeros((2, 2, 2))
    x[..., 0] = 1; y[..., 1] = 1
    assert np.allclose(calculate_sam(x, y), np.pi / 2)


def test_cva_known_value():
    a = np.zeros((1, 1, 2)); b = np.zeros((1, 1, 2)); b[0, 0] = [3, 4]
    assert np.isclose(calculate_cva(a, b)[0, 0], 5.0)


def test_spatial_support_uses_connected_component_size():
    ch = np.zeros((9, 9)); ch[3:6, 3:6] = 10; ch[3, 3] = 0
    expected = 1.0 - np.exp(-(8 - 1) / 8.0)
    assert np.isclose(calculate_spatial_evidence(ch, k=1.0)[4, 4], expected)


def test_spatial_isolated_pixel_is_low():
    ch = np.zeros((9, 9)); ch[4, 4] = 10
    assert calculate_spatial_evidence(ch, k=1.0)[4, 4] == 0.0


def test_wavelet_components_are_bounded():
    comps = wavelet_components(np.random.default_rng(1).random((33, 21)))
    assert comps["low"].shape == (33, 21)
    assert np.all(comps["hf_ratio"] >= 0) and np.all(comps["hf_ratio"] <= 1)


def test_temporal_is_in_unit_interval():
    t1 = np.random.default_rng(2).random((20, 20, 6)); t2 = t1.copy(); t2[:5, :5] += 1
    t = calculate_temporal_evidence(t1, t2)
    assert t.min() >= 0 and t.max() <= 1


def test_shape_mismatch_is_rejected():
    try:
        preprocess_with_report(np.zeros((4, 4, 3)), np.zeros((4, 5, 3)))
    except DataValidationError:
        return
    raise AssertionError("mismatched shapes must raise DataValidationError")


def test_nan_and_constant_bands_are_handled():
    t1 = np.random.default_rng(3).random((10, 10, 4)); t2 = t1.copy()
    t1[0, 0, 0] = np.nan; t1[:, :, 3] = 0.5; t2[:, :, 3] = 0.5  # constant band
    t1c, t2c, valid, report = preprocess_with_report(t1, t2)
    assert np.isfinite(t1c).all() and t1c.shape[2] == 3
    assert report.nonfinite_values == 1 and not valid[0, 0]


def test_normalize01_range():
    x = np.random.default_rng(4).normal(size=(30, 30))
    n = normalize01(x)
    assert n.min() >= 0 and n.max() <= 1


def test_mesa_model_runs_all_agents_and_decision_receives_evidence():
    t1, t2, gt, _ = make_synthetic_pair(height=60, width=60, bands=20, seed=1)
    model = create_model(t1, t2)
    run_investigation(model)
    res = get_investigation_results(model)
    assert set(res["available"]) == {"spectral", "wavelet", "temporal", "spatial", "noise"}
    assert res["classification_map"].shape == (60, 60)
    assert set(np.unique(res["classification_map"])).issubset({0, 1, 2, 3})
    assert res["final_score"].min() >= 0 and res["final_score"].max() <= 1
    assert "Decision Agent" in res["agent_reports"]


def test_ground_truth_is_not_an_input_to_the_model():
    params = set(inspect.signature(im.create_model).parameters)
    assert params == {"t1", "t2", "config"}, params


def test_ablation_removes_agents_cleanly():
    t1, t2, gt, _ = make_synthetic_pair(height=60, width=60, bands=20, seed=2)
    result = run_full_investigation(t1, t2, {"enabled_agents": ["spectral"]})
    assert result["available"] == ["spectral"]
    rows = run_ablation(t1, t2, gt, resolve_config())
    assert [r["level"] for r in rows] == ["A", "B", "C", "D"]


def test_evaluation_counts():
    pred = np.array([[1, 1], [0, 0]], bool); truth = np.array([[1, 0], [1, 0]], bool)
    m = evaluate(pred, truth)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert np.isclose(m["f1"], 0.5)


def test_predicted_change_respects_uncertain_flag():
    res = {"classification_map": np.array([[1, 3], [2, 0]], np.uint8)}
    assert predicted_change(res, False).sum() == 1
    assert predicted_change(res, True).sum() == 2


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
