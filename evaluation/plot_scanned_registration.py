"""Plot the selected full-fragment registration examples in one figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from evaluate_scanned import apply_pose, read_ply_xyz


CASES = (
    ("fpfh_ransac_icp", 15, "FPFH + RANSAC + ICP", "Success"),
    ("prnet2048", 79, "PRNet-style (2,048 points)", "Failure"),
    ("prnet", 34, "PRNet-style", "Threshold failure"),
)
SOURCE_COLOR = "#B74E29"
TARGET_COLOR = "#13717D"
INK = "#192826"


def projection(data_root: Path, row: dict) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    sample = data_root / str(row["pair_id"]) / "fragments"
    rng = np.random.default_rng(row["pair_id"])
    source = read_ply_xyz(sample / "fragment_A.ply")
    target = read_ply_xyz(sample / "fragment_B.ply")
    source = source[rng.choice(len(source), min(5000, len(source)), replace=False)]
    target = target[rng.choice(len(target), min(5000, len(target)), replace=False)]
    reference = apply_pose(source, np.asarray(row["reference_mm"]))
    predicted = apply_pose(source, np.asarray(row["prediction_mm"]))
    assembled = np.vstack((reference, target))
    center = assembled.mean(axis=0)
    _, _, axes = np.linalg.svd(assembled - center, full_matrices=False)
    target_xy, *source_xy = [(points - center) @ axes[:2].T for points in (target, source, reference, predicted)]
    return target_xy, tuple(source_xy)


def plot(benchmark: Path, output: Path) -> None:
    config = json.loads((benchmark / "run_config.json").read_text(encoding="utf-8"))
    data_root = Path(config["data_root"])
    fig, axes = plt.subplots(3, 4, figsize=(11.2, 6.1), gridspec_kw={"width_ratios": [0.92, 1, 1, 1]})
    fig.subplots_adjust(left=0.035, right=0.985, top=0.91, bottom=0.09, wspace=0.10, hspace=0.28)
    for index, (method, pair_id, name, status) in enumerate(CASES):
        predictions = json.loads((benchmark / f"{method}_predictions.json").read_text(encoding="utf-8"))
        row = next(item for item in predictions if item["pair_id"] == pair_id)
        if row["status"] != "ok" or row["success"] != (status == "Success"):
            raise ValueError(f"Unexpected saved result for {method}, pair {pair_id}")
        target, alignments = projection(data_root, row)
        combined = np.vstack((target, *alignments))
        (x0, y0), (x1, y1) = combined.min(axis=0), combined.max(axis=0)
        x_pad = max(2, (x1 - x0) * 0.035)
        y_center = (y0 + y1) / 2
        y_span = max((y1 - y0) * 1.18, 0.37 * (x1 - x0))
        distance_span = x1 - x0
        y_limits = min(y_center - y_span / 2, y0 - 0.105 * distance_span), y_center + y_span / 2
        scale_span = 20 if x1 - x0 >= 90 else 10

        annotation = axes[index, 0]
        annotation.set_axis_off()
        annotation.text(0, 0.76, f"({chr(97 + index)}) Pair {pair_id}  ·  {status}", color=INK, fontsize=11, fontweight="bold")
        annotation.text(0, 0.55, name, color=INK, fontsize=10.5)
        annotation.text(0, 0.08,
                        f"RE {row['rotation_deg']:.2f}°\nTE {row['translation_normalized']:.4f}\n"
                        f"Pose RMSE {row['pose_rmse_normalized']:.4f}",
                        color=INK, fontsize=9.4, linespacing=1.35)

        for panel, (axis, source) in enumerate(zip(axes[index, 1:], alignments)):
            axis.scatter(*target.T, s=0.68, alpha=0.50, color=TARGET_COLOR, linewidths=0)
            axis.scatter(*source.T, s=0.68, alpha=0.50, color=SOURCE_COLOR, linewidths=0)
            axis.set(xlim=(x0 - x_pad, x1 + x_pad), ylim=y_limits, aspect="equal")
            axis.set_axis_off()
            if index == 0:
                axis.set_title(("Initial scan poses", "Reference alignment", "Predicted alignment")[panel],
                               fontsize=12, fontweight="bold", color=INK, pad=10)
            if panel == 2:
                bar_right = x1
                bar_y = y0 - 0.038 * distance_span
                axis.plot([bar_right - scale_span, bar_right], [bar_y, bar_y], color=INK, lw=1.1,
                          solid_capstyle="butt")
                axis.annotate(f"{scale_span} mm", (bar_right - scale_span / 2, bar_y),
                              xytext=(0, -2), textcoords="offset points", ha="center", va="top", fontsize=7.5, color=INK)

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=5, color=color, label=label)
               for color, label in ((SOURCE_COLOR, "Source fragment A"), (TARGET_COLOR, "Target fragment B"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.59, 0.023), labelcolor=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.benchmark_output, args.output)
