"""Regenerate the comparison figures from archived Ultralytics results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


COLORS = {
    "YOLOv8n CIoU": "#006633",
    "YOLOv8n DIoU": "#e69f00",
    "YOLOv8s CIoU": "#0072b2",
}
RUNS = {
    "YOLOv8n CIoU": "person_ciou_baseline",
    "YOLOv8n DIoU": "person_diou_proposed",
    "YOLOv8s CIoU": "person_yolov8s_ciou_baseline",
}
METRICS = ["Precision", "Recall", "mAP@50", "mAP@50–95"]


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def training_curves(root: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for label, run in RUNS.items():
        df = pd.read_csv(root / run / "results.csv")
        axes[0].plot(df["epoch"], df["metrics/mAP50-95(B)"], lw=2, label=label, color=COLORS[label])
        axes[1].plot(df["epoch"], df["val/box_loss"], lw=2, label=label, color=COLORS[label])
    axes[0].set_title("Validation mAP@50–95 during training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("mAP@50–95")
    axes[0].grid(alpha=0.25)
    axes[1].set_title("Validation box loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    save(fig, output / "training_curves.png")


def grouped(values: dict[str, list[float]], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    width = 0.24
    x = range(len(METRICS))
    for offset, (label, scores) in zip((-width, 0, width), values.items()):
        bars = ax.bar([i + offset for i in x], scores, width, label=label, color=COLORS[label])
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    ax.set_xticks(list(x), METRICS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    training_curves(args.results_root, args.output)
    grouped(
        {
            "YOLOv8n CIoU": [0.895, 0.856, 0.908, 0.488],
            "YOLOv8n DIoU": [0.887, 0.859, 0.908, 0.481],
            "YOLOv8s CIoU": [0.892, 0.870, 0.920, 0.497],
        },
        "HIT-UAV test-set comparison",
        args.output / "hit_uav_comparison.png",
    )
    grouped(
        {
            "YOLOv8n CIoU": [0.232, 0.189, 0.164, 0.066],
            "YOLOv8n DIoU": [0.260, 0.272, 0.205, 0.085],
            "YOLOv8s CIoU": [0.353, 0.275, 0.255, 0.103],
        },
        "AIResQ external-test comparison",
        args.output / "airesq_comparison.png",
    )


if __name__ == "__main__":
    main()
