"""Spectral Forensics: run the full investigation on one dataset.

    python main.py                  # processed Hermiston if present, else the demo scene
    python main.py --synthetic      # force the synthetic demo scene
    python main.py --experiments    # also run the full experiment suite (slower)

Pipeline:  load -> preprocess -> Mesa investigation -> decision -> evaluate -> save
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import ROOT, load_config  # noqa: E402
from data_engine.dataset_loader import export_processed, load_dataset, load_metadata  # noqa: E402
from mesa_system.investigation_model import (  # noqa: E402
    CLASS_NAMES, create_model, get_investigation_results, run_investigation,
)
from research_module import visualization as viz  # noqa: E402
from research_module.baseline import run_baseline  # noqa: E402
from research_module.evaluation import evaluate, predicted_change  # noqa: E402
from research_module.report_generator import write_main_report  # noqa: E402
from research_module.run_experiments import run_suite  # noqa: E402
from research_module.synthetic_generator import ensure_demo_dataset  # noqa: E402


def resolve_dataset(cfg: dict, force_synthetic: bool, explicit: str | None) -> Path:
    if force_synthetic:
        return ensure_demo_dataset(ROOT / cfg["dataset"]["demo_dir"], cfg)
    if explicit:
        return Path(explicit)
    processed = ROOT / cfg["dataset"]["processed_dir"]
    if (processed / "hermiston_t1.npy").exists():
        return processed
    raw = ROOT / cfg["dataset"]["raw_dir"]
    if any(raw.glob("*.mat")):
        print("Processed arrays not found. Exporting them from the raw .mat file ...")
        export_processed(raw, processed, cfg["dataset"]["expected_bands"], cfg["dataset"]["mat_keys"])
        return processed
    print("!! No Hermiston data found (dataset/processed or dataset/raw/hermiston).")
    print("!! Running the SYNTHETIC demo scene instead. See README.md to add Hermiston.")
    return ensure_demo_dataset(ROOT / cfg["dataset"]["demo_dir"], cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spectral Forensics investigation")
    parser.add_argument("--config", default=None, help="path to config.json (default: project root)")
    parser.add_argument("--dataset", default=None, help="folder with processed arrays, or a .mat file")
    parser.add_argument("--synthetic", action="store_true", help="use the synthetic demo scene")
    parser.add_argument("--experiments", action="store_true", help="also run the experiment suite")
    parser.add_argument("--out", default=str(ROOT / "results"), help="output folder")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    for sub in ("maps", "graphs", "reports"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print(" SPECTRAL FORENSICS: multi-agent change investigation")
    print("=" * 64)
    data_dir = resolve_dataset(cfg, args.synthetic, args.dataset)
    meta = load_metadata(data_dir)
    t1, t2, gt = load_dataset(data_dir, cfg["dataset"]["expected_bands"], cfg["dataset"]["mat_keys"])
    print(f"[1/5] Loaded '{meta.get('name', data_dir.name)}': shape {t1.shape}, "
          f"{int(gt.sum()):,} labelled changed pixels")

    model = create_model(t1, t2, cfg)
    run_investigation(model)
    results = get_investigation_results(model)
    print(f"[2/5] Mesa investigation finished. Evidence channels: {results['available']}")

    count_uncertain = cfg["decision"]["count_uncertain_as_change"]
    pred = predicted_change(results, count_uncertain)
    valid = results["valid"]
    metrics_multi = evaluate(pred, gt.astype(bool), valid)

    base = run_baseline(results["t1"], results["t2"], valid, cfg["baseline"]["k"])
    metrics_base = evaluate(base["change_map"], gt.astype(bool), valid)
    print("[3/5] Evaluated against reference labels (evaluation only)")

    metrics_df = pd.DataFrame([
        {"method": "Baseline (SAM+CVA threshold)", **metrics_base},
        {"method": "Multi-agent investigation", **metrics_multi},
    ])
    metrics_df.to_csv(out / "metrics.csv", index=False)

    counts = {CLASS_NAMES[c]: int(np.sum(results["classification_map"] == c)) for c in CLASS_NAMES}
    np.save(out / "maps" / "classification_map.npy", results["classification_map"])
    np.save(out / "maps" / "final_score.npy", results["final_score"])
    viz.plot_scene(results["t1"], results["t2"], gt, out / "maps" / "scene_overview.png")
    viz.plot_evidence_panel(results, out / "maps" / "evidence_panel.png")
    viz.plot_classification(results, gt, out / "maps" / "verdict_map.png")
    print("[4/5] Saved maps, metrics and figures to", out)

    write_main_report({
        "dataset": meta.get("name", data_dir.name),
        "verdict_counts": counts,
        "metrics": metrics_df,
        "preprocessing": results["preprocessing"],
        "exchange_log": results["exchange_log"],
    }, out / "reports" / "main_report.md")

    if args.experiments:
        print("[5/5] Running the experiment suite (this takes a little while) ...")
        run_suite(t1, t2, gt, cfg, out_dir=out, meta=meta)
        print("      experiment tables, graphs and report written to", out)
    else:
        print("[5/5] Skipped experiments (use --experiments to run them).")

    print("\nSummary")
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nVerdicts:", counts)
    print("Done.")


if __name__ == "__main__":
    main()
