"""Figures: example detections, precision-recall curves, and the ablation bar chart."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

BLUE, ORANGE, GREEN, GREY, DARK = "#0072B2", "#D55E00", "#009E73", "#BBBBBB", "#444444"
CLASS_COLOUR = {1: ORANGE, 2: BLUE}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 9, "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def _draw_boxes(ax, boxes, labels, colour=None, ls="-", lw=1.2, scores=None, names=None):
    for i, (b, l) in enumerate(zip(np.asarray(boxes).reshape(-1, 4), np.asarray(labels))):
        c = colour or CLASS_COLOUR.get(int(l), GREEN)
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                               fill=False, edgecolor=c, lw=lw, ls=ls))
        if scores is not None and names is not None:
            ax.text(b[0], max(b[1] - 2, 6), f"{names[int(l) - 1]} {scores[i]:.1f}",
                    color=c, fontsize=6, ha="left", va="bottom")


def detection_grid(dataset, detections, path, class_names, n: int = 6,
                   max_per_image: int = 4, title: str = "") -> None:
    """Predictions (solid, labelled) against ground truth (dashed white).

    Only the highest-scoring few detections per image are drawn. Average precision is
    computed over the full unthresholded ranked list, which runs to tens of boxes an
    image; drawing all of them would be an unreadable picture of a number that is already
    reported exactly.
    """
    apply_style()
    n = min(n, len(dataset))
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.5 * rows))
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        if k >= n:
            ax.axis("off")
            continue
        s, d = dataset[k], detections[k]
        ax.imshow(s["image"])
        _draw_boxes(ax, s["boxes"], s["labels"], colour="#FFFFFF", ls=(0, (3, 2)), lw=1.0)
        order = np.argsort(-d["scores"])[:max_per_image]
        _draw_boxes(ax, d["boxes"][order], d["labels"][order],
                    scores=d["scores"][order], names=class_names)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(f"{title}   (dashed white: ground truth; top {max_per_image} detections shown)",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def pr_curves(results: dict, path: str | Path, title: str) -> None:
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    for (name, res), col in zip(results.items(), [BLUE, ORANGE, DARK, GREEN]):
        for cls, d in res["per_class"].items():
            ax.plot(d["curve"]["recall"], d["curve"]["precision"], color=col,
                    ls="-" if cls == list(res["per_class"])[0] else (0, (3, 2)), lw=1.2,
                    label=f"{name}, {cls} (AP {d['ap']:.2f})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=6)
    fig.savefig(path)
    plt.close(fig)


def ablation_bars(rows: list[dict], path: str | Path, title: str) -> None:
    """mAP for each variant of the pipeline."""
    apply_style()
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    names = [r["variant"] for r in rows]
    vals = [r["mAP"] for r in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=[GREY if r.get("ceiling") else BLUE for r in rows], height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlim(0, max(1.0, max(vals) * 1.15))
    ax.set_xlabel("mAP at IoU 0.5")
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


def scene_examples(dataset, path, class_names, n: int = 6, title: str = "") -> None:
    apply_style()
    n = min(n, len(dataset))
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for k, ax in enumerate(axes.ravel()):
        if k >= n:
            ax.axis("off")
            continue
        s = dataset[k]
        ax.imshow(s["image"])
        _draw_boxes(ax, s["boxes"], s["labels"], lw=1.3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [plt.Line2D([], [], color=CLASS_COLOUR[i + 1], lw=2, label=c)
               for i, c in enumerate(class_names)]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)
