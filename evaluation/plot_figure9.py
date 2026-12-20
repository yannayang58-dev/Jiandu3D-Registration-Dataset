"""Reproduce Figure 9 with all finite vertices from the 108 scanned pairs.

The comparison module supplies the height-map, feature and plot functions.
Pass the path to compare_fracture_realism_nested.py, the scan_real_0 root,
the original features_all.csv and the destination JPEG as CLI arguments.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_comparison(path):
    spec = importlib.util.spec_from_file_location("fracture_comparison", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import comparison functions from {path}")
    comparison = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(comparison)
    comparison.o3d.utility.set_verbosity_level(
        comparison.o3d.utility.VerbosityLevel.Error
    )
    if comparison.gaussian_filter is None or comparison.QuantileTransformer is None:
        raise RuntimeError("Figure 9 uses SciPy Gaussian filtering and scikit-learn's quantile transformer.")
    return comparison


def read_scanned_vertices(comparison, path):
    vertex_count = None
    with path.open("rb") as ply:
        for line in ply:
            fields = line.split()
            if fields[:2] == [b"element", b"vertex"]:
                vertex_count = int(fields[2])
            if fields == [b"end_header"]:
                break
    if vertex_count is None:
        raise ValueError(f"No PLY header vertex count in {path}")

    mesh = comparison.o3d.io.read_triangle_mesh(str(path), enable_post_processing=False)
    points = np.asarray(mesh.vertices, dtype=np.float64)
    if len(points) == 0:
        cloud = comparison.o3d.io.read_point_cloud(
            str(path), remove_nan_points=False, remove_infinite_points=False
        )
        points = np.asarray(cloud.points, dtype=np.float64)
    if len(points) != vertex_count:
        raise ValueError(f"{path} declares {vertex_count} vertices, but Open3D loaded {len(points)}")

    finite = np.isfinite(points).all(axis=1)
    kept = points if finite.all() else points[finite]
    return kept, vertex_count, int((~finite).sum())


def scan_features(comparison, root):
    rows = []
    totals = {"declared_vertices": 0, "finite_vertices": 0, "invalid_vertices": 0}
    for case in range(108):
        folder = root / str(case) / "fracture_faces"
        for side in ("A", "B"):
            stem = "frature_A" if (case, side) == (53, "A") else f"fracture_{side}"
            path = folder / f"{stem}.ply"
            points, declared, invalid = read_scanned_vertices(comparison, path)
            if len(points) < 3:
                raise ValueError(f"Cannot define a three-dimensional local frame for {path}")
            totals["declared_vertices"] += declared
            totals["finite_vertices"] += len(points)
            totals["invalid_vertices"] += invalid

            local = comparison.pca_local_coordinates(points)
            height_map, _ = comparison.make_height_map(local, grid_size=128)
            rows.append(
                {
                    "group": "real",
                    "sample_id": str(case),
                    "face_id": side,
                    **comparison.roughness_features(height_map),
                    **comparison.visual_morphology_features(height_map),
                }
            )
    return pd.DataFrame(rows), totals


def summarize(comparison, frame):
    synthetic = frame[frame["group"] == "synthetic"]
    report = {
        "real_faces": int((frame["group"] == "real").sum()),
        "synthetic_faces": len(synthetic),
        "synthetic_modes": {str(mode): int(total) for mode, total in synthetic.groupby("mode").size().items()},
    }
    for feature in ("Sa", "Sz"):
        report[feature] = {}
        for group, data in frame.groupby("group"):
            values = data[feature].to_numpy()
            report[feature][group] = {
                "mean": float(np.mean(values)),
                "q1_median_q3": np.quantile(values, [0.25, 0.5, 0.75]).tolist(),
            }

    subset = comparison.balanced_sample_for_plot(frame, max_per_group=500, seed=0)
    labels, matrix = comparison.prepare_visual_feature_matrix(subset)
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular, basis = np.linalg.svd(matrix, full_matrices=False)
    projected = matrix @ basis[:2].T
    report["pca"] = {
        "variance_fractions": (singular[:2] ** 2 / (singular ** 2).sum()).tolist(),
        "n": {group: int(np.sum(labels == group)) for group in ("real", "synthetic")},
        "median": {
            group: np.median(projected[labels == group], axis=0).tolist()
            for group in ("real", "synthetic")
        },
    }
    return report


def export_figure(comparison, frame, output):
    panels = (
        ("visual_morphology_pca_lowpass.png", "(a) Low-pass visual morphology PCA"),
        ("boxplot_Sa.png", "(b) Surface roughness Sa"),
        ("boxplot_Sz.png", "(c) Surface height range Sz"),
    )
    panel_width, plot_height, caption_height = 1330, 1060, 107
    canvas = Image.new("RGB", (len(panels) * panel_width, plot_height + caption_height), "white")
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "times.ttf"
    font_name = str(font_path) if font_path.exists() else "DejaVuSerif.ttf"
    font = ImageFont.truetype(font_name, 53)
    draw = ImageDraw.Draw(canvas)
    with TemporaryDirectory(prefix="jiandu-figure9-") as temporary:
        plot_dir = Path(temporary)
        comparison.plot_visual_morphology_pca_lowpass(frame, plot_dir)
        comparison.plot_feature_boxplots(frame[["group", "Sa", "Sz"]], plot_dir)
        for index, (filename, caption) in enumerate(panels):
            with Image.open(plot_dir / filename) as panel:
                image = ImageOps.contain(
                    panel.convert("RGB"), (panel_width - 12, plot_height), Image.Resampling.LANCZOS
                )
            canvas.paste(
                image,
                (
                    index * panel_width + (panel_width - image.width) // 2,
                    (plot_height - image.height) // 2,
                ),
            )
            draw.text(
                ((index + 0.5) * panel_width, plot_height + caption_height / 2),
                caption, font=font, fill="black", anchor="mm",
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, "JPEG", quality=96, subsampling=0, dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-script", required=True, type=Path)
    parser.add_argument("--scanned-root", required=True, type=Path)
    parser.add_argument("--synthetic-features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="Optional destination for JSON summary statistics.")
    args = parser.parse_args()

    comparison = load_comparison(args.comparison_script)
    scanned, point_counts = scan_features(comparison, args.scanned_root)
    original = pd.read_csv(args.synthetic_features)
    synthetic = original[original["group"] == "synthetic"]
    if (len(scanned), len(synthetic)) != (216, 4998):
        raise ValueError(f"Expected 216 scanned faces and 4,998 synthetic records, got {len(scanned)} and {len(synthetic)}")
    frame = pd.concat([scanned, synthetic], ignore_index=True)
    fields = ["Sa", "Sz", *comparison.VISUAL_FEATURE_COLUMNS]
    if not np.isfinite(frame[fields].to_numpy()).all():
        raise ValueError("All selected descriptors must be finite to include every face.")

    summary = summarize(comparison, frame)
    summary["scanned_point_counts"] = point_counts
    export_figure(comparison, frame, args.output)
    result = json.dumps(summary, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
