"""Step 1 of the pipeline: turn the raw Hermiston .mat file into fast NumPy arrays.

Usage:
    python prepare_dataset.py                      # uses config.json paths
    python prepare_dataset.py --raw my_folder --out dataset/processed

Prints an inspection report (shapes, bands, invalid values, class counts) so
the team can verify the data before any analysis. The same steps run in Colab
(colab/prepare_hermiston_colab.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import ROOT, load_config
from data_engine.dataset_loader import export_processed, load_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--raw", default=None, help="folder that contains the .mat file")
    parser.add_argument("--out", default=None, help="folder for processed .npy files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw = Path(args.raw) if args.raw else ROOT / cfg["dataset"]["raw_dir"]
    out = Path(args.out) if args.out else ROOT / cfg["dataset"]["processed_dir"]

    print(f"Reading raw data from: {raw}")
    meta = export_processed(raw, out, cfg["dataset"]["expected_bands"], cfg["dataset"]["mat_keys"])

    t1 = np.load(out / "hermiston_t1.npy")
    t2 = np.load(out / "hermiston_t2.npy")
    gt = np.load(out / "ground_truth.npy")
    print("\n=== Inspection report ===")
    print(f"T1 shape (H, W, bands): {t1.shape}  dtype {t1.dtype}")
    print(f"T2 shape (H, W, bands): {t2.shape}  dtype {t2.dtype}")
    print(f"Non-finite values  T1: {int(np.count_nonzero(~np.isfinite(t1)))}  T2: {int(np.count_nonzero(~np.isfinite(t2)))}")
    print(f"Ground-truth classes: {meta['class_counts']}")
    print(f"Changed pixels: {meta['changed_pixels']:,} of {meta['total_pixels']:,}")
    print(f"Keys used from .mat: {meta['mat_keys_used']}")
    print(f"\nSaved to {out}")
    print("Metadata:", load_metadata(out).get("name"))


if __name__ == "__main__":
    main()
