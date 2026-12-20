"""Draw qualitative full-fragment alignments for the archived scanned protocol."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_scanned_registration import INK, SOURCE_COLOR, TARGET_COLOR, projection


def to_millimetres(transform: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    result = transform.copy()
    result[:3, 3] = scale * transform[:3, 3] + center - transform[:3, :3] @ center
    return result


def traditional_case(archive: Path, pair_id: int) -> dict:
    method = "fpfh_ransac"
    source = archive / "traditional" / method / f"test_{method}_details.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if r["sample_id"] == f"scanned_{pair_id:03d}")
    if row["ok"] != "True" or float(row["success"]) != 1.0:
        raise ValueError(f"{method} case {pair_id} did not pass the archived protocol's success rule")
    npz = archive.parent / "_archived_scanned_inputs" / "fracture" / "test" / "scanned" / Path(row["npz"]).name
    with np.load(npz) as data:
        if str(data["pair_type"].item()) != "A_to_B" or not bool(data["normalized"].item()):
            raise ValueError(f"Unexpected coordinate or transform convention for {npz}")
        center = data["norm_center"].astype(np.float64)
        scale = float(data["norm_scale"].item())
        estimate = np.asarray(json.loads(row["T_pred"]), dtype=np.float64)
        reference = np.asarray(data["transform_gt"], dtype=np.float64)
    return {
        "pair_id": pair_id,
        "rotation_deg": float(row["R_error"]),
        "translation_normalized": float(row["t_error"]),
        "pose_rmse_normalized": float(row["rmse"]),
        "prediction_mm": to_millimetres(estimate, center, scale),
        "reference_mm": to_millimetres(reference, center, scale),
    }


def learned_case(learned: Path, method: str, pair_id: int) -> dict:
    rows = json.loads((learned / f"{method}_predictions.json").read_text(encoding="utf-8"))
    row = next(r for r in rows if r["pair_id"] == pair_id)
    if row.get("status", "ok") != "ok" or row["success"]:
        raise ValueError(f"Expected a valid failed prediction for {method}, case {pair_id}")
    for field in ("prediction_mm", "reference_mm"):
        matrix = np.asarray(row[field])
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {field} for {method}, case {pair_id}")
    return row


def limits(target: np.ndarray, *fragments: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    points = np.vstack((target, *fragments))
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    center = (lower + upper) / 2
    width = max(float(upper[0] - lower[0]), 1)
    height = max(float(upper[1] - lower[1]), 1)
    return (
        (center[0] - 0.55 * width, center[0] + 0.55 * width),
        (center[1] - 0.6 * height - 0.06 * width, center[1] + 0.6 * height),
    )


def scale_bar(axis, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    width = xlim[1] - xlim[0]
    span = max(v for v in (1, 2, 5, 10, 20, 50, 100) if v <= max(1, width * 0.24))
    x = xlim[1] - 0.04 * width
    y = ylim[0] + 0.10 * (ylim[1] - ylim[0])
    axis.plot((x - span, x), (y, y), color=INK, lw=1.05, solid_capstyle="butt")
    axis.annotate(f"{span} mm", (x - span / 2, y), xytext=(0, -2), textcoords="offset points",
                  ha="center", va="top", fontsize=8, color=INK)


def plot(raw: Path, archive: Path, learned: Path, output: Path, success_id: int) -> None:
    cases = (
        ("FPFH + RANSAC", "Success", traditional_case(archive, success_id)),
        ("PRNet-style (2,048 points)", "Failure", learned_case(learned, "prnet2048", 79)),
        ("PRNet-style", "Threshold failure", learned_case(learned, "prnet", 34)),
    )
    figure, axes = plt.subplots(3, 4, figsize=(11.6, 5.8), gridspec_kw={"width_ratios": [0.90, 1, 1, 1]})
    figure.subplots_adjust(left=0.026, right=0.987, top=0.89, bottom=0.09, wspace=0.10, hspace=0.22)
    titles = ("Initial scan poses", "Reference alignment", "Predicted alignment")
    for axis, title in zip(axes[0, 1:], titles, strict=True):
        position = axis.get_position(original=True)
        figure.text((position.x0 + position.x1) / 2, 0.915, title,
                    fontsize=12, fontweight="bold", color=INK, ha="center", va="bottom")
    for index, (method, status, row) in enumerate(cases):
        target, (initial, reference, predicted) = projection(raw, row)
        initial_limits = limits(target, initial)
        alignment_limits = limits(target, reference, predicted)
        annotation = axes[index, 0]
        annotation.set_axis_off()
        annotation.text(0, 0.84, f"({chr(97 + index)}) Pair {row['pair_id']:03d}  ·  {status}",
                        color=INK, fontsize=11.2, fontweight="bold")
        annotation.text(0, 0.62, method, color=INK, fontsize=10.6)
        annotation.text(
            0, 0.19,
            f"RE  {row['rotation_deg']:.2f}°\nTE  {row['translation_normalized']:.4f}\n"
            f"Pose RMSE  {row['pose_rmse_normalized']:.4f}",
            color=INK, fontsize=9.5, linespacing=1.37,
        )
        for column, (axis, source) in enumerate(zip(axes[index, 1:], (initial, reference, predicted), strict=True)):
            xlim, ylim = initial_limits if column == 0 else alignment_limits
            axis.scatter(*target.T, s=0.68, alpha=0.58, color=TARGET_COLOR, linewidths=0)
            axis.scatter(*source.T, s=0.68, alpha=0.58, color=SOURCE_COLOR, linewidths=0)
            axis.set(xlim=xlim, ylim=ylim, aspect="equal")
            axis.set_axis_off()
            if column in (0, 2):
                scale_bar(axis, xlim, ylim)
        print(f"{row['pair_id']:03d} {method}: RE={row['rotation_deg']:.6f}, "
              f"TE={row['translation_normalized']:.8f}, pose RMSE={row['pose_rmse_normalized']:.8f}")
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=5, color=color, label=label)
        for color, label in ((SOURCE_COLOR, "Source fragment A"), (TARGET_COLOR, "Target fragment B"))
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10,
                  bbox_to_anchor=(0.60, 0.023), labelcolor=INK)
    figure.savefig(output, dpi=360, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--learned", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--success-id", type=int, default=51)
    params = parser.parse_args()
    plot(params.raw, params.archive, params.learned, params.output, params.success_id)
