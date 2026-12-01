"""Matplotlib figures. Every function returns a Figure and optionally saves it to disk.

Styling follows the app's design system: ivory on warm charcoal, one amber accent.
Only colours, type and spacing live here; the data handling is unchanged.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

# ---------------------------------------------------------------- palette
PANEL_BG = "#0F0C04"   # matches the app background so charts sit flush on the page
TEXT = "#F4F0E6"
MUTED = "#A29D90"
FAINT = "#77736A"
GRID = "#2A2518"
LINE = "#3E3823"
ACCENT = "#CF9802"

# Verdict classes. Muted sage / brick / amber so they read as data, not decoration.
# "No change" is a dark tone on purpose: the three meaningful classes should stand out.
CLASS_COLOURS = {0: "#2A2518", 1: "#8FAE7E", 2: "#C4694F", 3: ACCENT}
CLASS_LABELS = {0: "No change", 1: "Genuine change", 2: "Noise-suspected", 3: "Uncertain / conflicting"}
CLASS_CMAP = ListedColormap([CLASS_COLOURS[i] for i in range(4)])

# One warm sequential scale for every evidence / magnitude map: dark = low, ivory = high.
EVIDENCE_CMAP = LinearSegmentedColormap.from_list(
    "evidence", ["#17130A", "#6B4E04", ACCENT, TEXT]
)
MASK_CMAP = ListedColormap(["#17130A", TEXT])  # reference labels: unchanged / changed

# Baseline in neutral grey, investigation levels stepping up to the accent and ivory.
METHOD_COLOURS = [FAINT, "#7D6420", "#A67C0C", ACCENT, TEXT]
METHOD_MARKERS = ["o", "s", "^", "D", "v"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Instrument Sans", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.titlelocation": "left",
    "axes.titlesize": 10.5,
    "axes.labelsize": 9,
    "legend.frameon": False,
    "savefig.facecolor": PANEL_BG,
})


def _style(fig):
    fig.patch.set_facecolor(PANEL_BG)
    for ax in fig.get_axes():
        ax.set_facecolor(PANEL_BG)
        ax.title.set_color(TEXT)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.6)
        for name, spine in ax.spines.items():
            spine.set_color(LINE)
            if name in ("top", "right"):
                spine.set_visible(False)


def _grid(ax, axis="y"):
    """Quiet reference lines behind bars and lines."""
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def _legend(ax, **kwargs):
    return ax.legend(fontsize=8, facecolor=PANEL_BG, labelcolor=TEXT, frameon=False, **kwargs)


def _save(fig, path):
    if path:
        fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def false_colour(cube: np.ndarray, fractions=(0.8, 0.5, 0.2)) -> np.ndarray:
    """Three bands spread across the spectrum, stretched to [0, 1] for display."""
    bands = cube.shape[2]
    idx = [int(round(f * (bands - 1))) for f in fractions]
    rgb = np.stack([cube[:, :, i] for i in idx], axis=-1).astype(np.float64)
    lo, hi = np.percentile(rgb, [2, 98])
    return np.clip((rgb - lo) / max(hi - lo, 1e-9), 0, 1)


def plot_scene(t1, t2, gt=None, path=None, fractions=(0.8, 0.5, 0.2)):
    panels = [("Date 1 (T1)", false_colour(t1, fractions)), ("Date 2 (T2)", false_colour(t2, fractions))]
    diff = np.sqrt(((t2 - t1) ** 2).sum(axis=2))
    panels.append(("Change magnitude (CVA)", diff))
    if gt is not None:
        panels.append(("Reference change map", gt))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
    for ax, (title, img) in zip(axes, panels):
        if img.ndim == 2 and title.startswith("Change"):
            ax.imshow(img, cmap=EVIDENCE_CMAP)
        elif img.ndim == 2:
            ax.imshow(img, cmap=MASK_CMAP)
        else:
            ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)


def plot_evidence_panel(result: dict, path=None):
    keys = [("spectral", "Spectral"), ("wavelet", "Wavelet"), ("temporal", "Temporal"),
            ("spatial", "Spatial"), ("noise", "Noise suspicion"), ("final_score", "Genuine-change score")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (key, title) in zip(axes.ravel(), keys):
        im = ax.imshow(result[key], cmap=EVIDENCE_CMAP, vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)


def plot_classification(result: dict, gt=None, path=None):
    verdict = result["classification_map"]
    ncols = 2 if gt is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 6))
    axes = np.atleast_1d(axes)
    axes[0].imshow(verdict, cmap=CLASS_CMAP, vmin=0, vmax=3, interpolation="nearest")
    axes[0].set_title("Multi-agent verdict")
    axes[0].axis("off")
    axes[0].legend(handles=[Patch(facecolor=CLASS_COLOURS[i], edgecolor=LINE, label=CLASS_LABELS[i])
                            for i in range(4)],
                   loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8,
                   facecolor=PANEL_BG, labelcolor=TEXT, frameon=False)
    if gt is not None:
        axes[1].imshow(gt, cmap=MASK_CMAP, interpolation="nearest")
        axes[1].set_title("Reference change map (evaluation only)")
        axes[1].axis("off")
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)


def plot_scenario_f1(df, path=None):
    scenarios = list(dict.fromkeys(df["scenario"]))
    methods = list(dict.fromkeys(df["method"]))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, method in enumerate(methods):
        sub = df[df["method"] == method].set_index("scenario").reindex(scenarios)
        xs = np.arange(len(scenarios)) + i * width
        ax.bar(xs, sub["f1"].values, width=width * 0.9, label=method,
               color=METHOD_COLOURS[i % len(METHOD_COLOURS)])
    ax.set_xticks(np.arange(len(scenarios)) + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(scenarios, rotation=12, color=MUTED, fontsize=8)
    ax.set_ylabel("F1-score", color=MUTED)
    ax.set_ylim(0, 1)
    ax.set_title("F1 by scenario: conventional baseline vs. investigation levels", color=TEXT)
    _grid(ax, "y")
    _legend(ax, loc="upper right")
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)


def plot_false_positive_rate(df, path=None):
    scenarios = list(dict.fromkeys(df["scenario"]))
    methods = list(dict.fromkeys(df["method"]))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, method in enumerate(methods):
        sub = df[df["method"] == method].set_index("scenario").reindex(scenarios)
        ax.plot(scenarios, sub["false_positive_rate"].values,
                marker=METHOD_MARKERS[i % len(METHOD_MARKERS)], markersize=5, linewidth=1.6,
                color=METHOD_COLOURS[i % len(METHOD_COLOURS)], label=method)
    ax.set_ylabel("False-positive rate", color=MUTED)
    ax.set_title("How often each method calls unchanged pixels 'changed' (lower is better)", color=TEXT)
    ax.tick_params(axis="x", rotation=12)
    _grid(ax, "y")
    _legend(ax)
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)


def plot_ablation(rows_df, path=None):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{r.level}: {r.configuration}" for r in rows_df.itertuples()]
    ax.barh(labels, rows_df["f1"].values, color=ACCENT, height=0.62)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1-score (Hermiston or demo scene)", color=MUTED)
    ax.set_title("Ablation: what each agent adds", color=TEXT)
    ax.invert_yaxis()
    _grid(ax, "x")
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)


def plot_evidence_separation(ev_df, path=None):
    """Mean evidence on truly changed pixels minus mean on unchanged pixels (higher = more discriminative)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    # Channels that separate change positively are amber; negative ones (e.g. noise, by design) are grey.
    bar_colours = [ACCENT if v >= 0 else FAINT for v in ev_df["separation"]]
    ax.bar(ev_df["evidence"], ev_df["separation"], color=bar_colours, width=0.62)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylabel("Mean(changed) - Mean(unchanged)", color=MUTED)
    ax.set_title("How well each evidence channel separates real change from no change", color=TEXT)
    _grid(ax, "y")
    _style(fig)
    fig.tight_layout()
    return _save(fig, path)
