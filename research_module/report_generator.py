"""Writes plain-text Markdown reports. Numbers come from the experiment tables, never typed in by hand."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path


def df_to_markdown(df, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(floatfmt.format(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_experiment_report(metrics_df, evidence_df, meta: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = meta.get("name", "unknown dataset")
    synthetic = meta.get("is_synthetic", False)
    body = [
        "# Spectral Forensics: Experiment Report",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"Dataset: **{scene}**" + ("  (synthetic: ground truth is known by construction; "
                                    "results demonstrate the pipeline, not real-world performance)" if synthetic else ""),
        "",
        "## 1. Scenarios",
        "",
        "| Scenario | Meaning |",
        "|---|---|",
        "| A_original | Original observations |",
        "| B_gaussian_noise | Gaussian sensor noise added to T2. Its truth is unchanged, so every flag is a false alarm. |",
        "| C_impulse_noise | Random extreme pixel values added to T2. Also unchanged truth. |",
        "| D_localized_modification | A known spectral modification planted in an unchanged area. Truth = original change + planted patch. |",
        "| E_noise_plus_modification | Gaussian noise on top of D. |",
        "",
        "## 2. Metrics: conventional baseline vs. investigation levels",
        "",
        df_to_markdown(metrics_df),
        "",
        "## 3. Evidence separation",
        "",
        "Mean evidence on truly changed pixels minus mean on unchanged pixels, per channel. "
        "Higher means the channel separates change from no change better.",
        "",
        df_to_markdown(evidence_df),
        "",
        "## 4. How to read these results",
        "",
        "- Precision: of the pixels flagged as change, how many really changed.",
        "- Recall: of the pixels that really changed, how many were flagged.",
        "- F1: the balance of precision and recall.",
        "- False-positive rate: how often unchanged pixels are wrongly flagged.",
        "- Level D is the full six-agent system. Levels A to C remove agents one at a time.",
        "",
        "## 5. Limitations",
        "",
        "- Thresholds and weights are proposed starting values. They were not tuned on the ground-truth labels.",
        "- Two acquisition dates cannot establish the duration or the exact cause of a change.",
        "- High-frequency energy is not automatically noise; the noise score is one piece of evidence among several.",
        "- Multi-class Hermiston labels are collapsed to binary change / no change for the primary evaluation.",
        "- The evidence support score is not a calibrated probability.",
    ]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return path


def write_main_report(summary: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Spectral Forensics: Single Investigation Report", "",
             f"Dataset: **{summary.get('dataset', 'unknown')}**", ""]
    lines += ["## Verdict counts", ""]
    for key, value in summary.get("verdict_counts", {}).items():
        lines.append(f"- {key}: {value:,} pixels")
    lines += ["", "## Metrics against reference labels", "",
              df_to_markdown(summary["metrics"]) if summary.get("metrics") is not None else "No labels available.",
              "", "## Preprocessing", ""]
    for key, value in summary.get("preprocessing", {}).items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## Exchange log", ""]
    for entry in summary.get("exchange_log", []):
        lines.append(f"- **{entry['agent']}** -> `{entry['evidence']}`: {entry['meaning']} "
                     f"(mean {entry['mean']}, max {entry['max']})")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
