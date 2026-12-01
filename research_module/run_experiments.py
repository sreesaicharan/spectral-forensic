"""The experiment suite: baseline vs. multi-agent under five scenarios, plus ablation.

Ground truth is used ONLY inside this module, to score the outputs.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from config import resolve_config
from data_engine.preprocessing import preprocess_with_report
from mesa_system.investigation_model import run_full_investigation
from research_module import visualization as viz
from research_module.ablation import ABLATIONS, config_for
from research_module.baseline import run_baseline
from research_module.evaluation import evaluate, predicted_change
from research_module.report_generator import write_experiment_report
from research_module.synthetic_generator import (
    add_gaussian_noise, add_impulse_noise, add_localized_modification,
)

BASELINE_LABEL = "Baseline (SAM+CVA threshold)"


def build_scenarios(t1, t2, gt, config: dict) -> "OrderedDict[str, dict]":
    exp = config["experiments"]
    seed = config["random_seed"]
    scenarios = OrderedDict()
    scenarios["A_original"] = {"t2": t2, "truth": gt,
                               "description": "Original observations"}
    scenarios["B_gaussian_noise"] = {
        "t2": add_gaussian_noise(t2, exp["gaussian_sigma_fraction"], seed),
        "truth": gt, "description": "Gaussian noise on T2 (truth unchanged)"}
    scenarios["C_impulse_noise"] = {
        "t2": add_impulse_noise(t2, exp["impulse_fraction"], seed),
        "truth": gt, "description": "Impulse noise on T2 (truth unchanged)"}
    mod_t2, mod_mask = add_localized_modification(
        t2, gt, exp["modification_size_fraction"], exp["modification_band_scale"], seed)
    scenarios["D_localized_modification"] = {
        "t2": mod_t2, "truth": (gt.astype(bool) | mod_mask),
        "description": "Known spectral modification planted in an unchanged area"}
    scenarios["E_noise_plus_modification"] = {
        "t2": add_gaussian_noise(mod_t2, exp["gaussian_sigma_fraction"], seed + 1),
        "truth": (gt.astype(bool) | mod_mask),
        "description": "Gaussian noise on top of D"}
    return scenarios


def run_suite(t1, t2, gt, config: dict | None = None, out_dir=None, meta: dict | None = None) -> dict:
    cfg = resolve_config(config)
    count_uncertain = cfg["decision"]["count_uncertain_as_change"]
    scenarios = build_scenarios(t1, t2, gt, cfg)

    metric_rows, evidence_rows = [], []
    for name, sc in scenarios.items():
        truth = sc["truth"].astype(bool)
        t1p, t2p, valid, _ = preprocess_with_report(t1, sc["t2"], cfg["preprocessing"]["drop_constant_bands"])

        base = run_baseline(t1p, t2p, valid, cfg["baseline"]["k"])
        m = evaluate(base["change_map"], truth, valid)
        metric_rows.append({"scenario": name, "method": BASELINE_LABEL, **m})

        for code, (label, agents) in ABLATIONS.items():
            result = run_full_investigation(t1, sc["t2"], config_for(cfg, agents))
            pred = predicted_change(result, count_uncertain)
            m = evaluate(pred, truth, result["valid"])
            metric_rows.append({"scenario": name, "method": f"{code}: {label}", **m})

            if code == "D":
                for key in ("spectral", "wavelet", "temporal", "spatial", "noise"):
                    values = result[key]
                    v = result["valid"]
                    pos, neg = values[v & truth], values[v & ~truth]
                    sep = float(pos.mean() - neg.mean()) if pos.size and neg.size else 0.0
                    evidence_rows.append({"scenario": name, "evidence": key, "separation": sep})

    metrics_df = pd.DataFrame(metric_rows)
    evidence_df = pd.DataFrame(evidence_rows)
    sep_summary = (evidence_df.groupby("evidence", sort=False)["separation"].mean()
                   .reset_index())
    ablation_df = metrics_df[(metrics_df["scenario"] == "A_original")
                             & metrics_df["method"].str.match(r"^[ABCD]:")].copy()
    ablation_df["level"] = ablation_df["method"].str[0]
    ablation_df["configuration"] = ablation_df["method"].str[3:]

    outputs = {"metrics": metrics_df, "evidence": sep_summary, "ablation": ablation_df}
    if out_dir is not None:
        out = Path(out_dir)
        (out / "graphs").mkdir(parents=True, exist_ok=True)
        (out / "reports").mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(out / "experiment_metrics.csv", index=False)
        sep_summary.to_csv(out / "evidence_separation.csv", index=False)
        viz.plot_scenario_f1(metrics_df, out / "graphs" / "scenario_f1.png")
        viz.plot_false_positive_rate(metrics_df, out / "graphs" / "false_positive_rate.png")
        viz.plot_ablation(ablation_df, out / "graphs" / "ablation_f1.png")
        viz.plot_evidence_separation(sep_summary, out / "graphs" / "evidence_separation.png")
        write_experiment_report(metrics_df, sep_summary, meta or {},
                                out / "reports" / "experiment_report.md")
    return outputs
