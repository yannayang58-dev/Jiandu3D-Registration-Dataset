"""Evaluate archived point-to-point ICP on saved synthetic test predictions."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d


CORRESPONDENCE_DISTANCE = 0.08
MAX_ITERATIONS = 50
POINT_COUNT = 1024
THRESHOLDS = {"rotation_deg": 5.0, "translation_normalized": 0.05, "pose_rmse_normalized": 0.05}
METRIC_NAMES = tuple(THRESHOLDS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_cloud(points):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def load_sample(root, entry, row):
    path = root.parent / entry["relative_npz"]
    key = ("category", "sample_id", "pair_type")
    if tuple(row[field] for field in key) != tuple(entry[field] for field in key):
        raise ValueError(f"Prediction order differs from test manifest at {path.name}")
    if row["status"] != "ok" or Path(row["npz"]).name != path.name:
        raise ValueError(f"Unavailable prediction or NPZ mismatch at {path.name}")
    with np.load(path) as stored:
        source = stored["source"]
        target = stored["target"]
        reference = np.eye(4)
        reference[:3, :3] = stored["R_gt"]
        reference[:3, 3] = stored["t_gt"].reshape(3)
    if not np.allclose(reference, row["reference_normalized"], atol=1e-7, rtol=0):
        raise ValueError(f"Reference transform differs at {path.name}")
    if source.shape != (2048, 3) or target.shape != source.shape:
        raise ValueError(f"Expected both packed point arrays to have shape (2048, 3): {path.name}")
    indices = np.linspace(0, 2047, POINT_COUNT).astype(np.int64)
    return source[indices].astype(np.float64), target[indices].astype(np.float64), reference


def refined_errors(source, estimate, reference):
    relative = estimate[:3, :3].T @ reference[:3, :3]
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    translation_difference = estimate[:3, 3] - reference[:3, 3]
    displacement = source @ (estimate[:3, :3] - reference[:3, :3]).T + translation_difference
    return {
        "rotation_deg": float(math.degrees(math.acos(cosine))),
        "translation_normalized": float(np.linalg.norm(translation_difference)),
        "pose_rmse_normalized": float(np.sqrt(np.mean(np.sum(displacement ** 2, axis=1)) + 1e-12)),
    }


def evaluate(args):
    manifest_path = args.data_root / "test_manifest.json"
    manifest = read_json(manifest_path)
    prediction_rows = read_json(args.predictions)
    if len(prediction_rows) != len(manifest) or len(manifest) != 1835:
        raise ValueError(f"Expected 1835 predictions and manifest records, got {len(prediction_rows)} and {len(manifest)}")
    estimator = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=MAX_ITERATIONS)
    records = []
    start = perf_counter()
    for index, (entry, row) in enumerate(zip(manifest, prediction_rows, strict=True), start=1):
        source, target, reference = load_sample(args.data_root, entry, row)
        initial = np.array(row["prediction_normalized"], dtype=np.float64)
        if initial.shape != (4, 4) or not np.isfinite(initial).all():
            raise ValueError(f"Invalid initialization at {entry['relative_npz']}")
        refined = o3d.pipelines.registration.registration_icp(
            make_cloud(source), make_cloud(target), CORRESPONDENCE_DISTANCE, initial, estimator, criteria
        )
        estimate = np.asarray(refined.transformation)
        if not np.isfinite(estimate).all():
            raise ValueError(f"Non-finite ICP transformation at {entry['relative_npz']}")
        before = {field: row[field] for field in METRIC_NAMES}
        after = refined_errors(source, estimate, reference)
        records.append({
            "category": row["category"],
            "sample_id": row["sample_id"],
            "pair_type": row["pair_type"],
            "npz": entry["relative_npz"],
            "before_success": all(before[key] <= cutoff for key, cutoff in THRESHOLDS.items()),
            "after_success": all(after[key] <= cutoff for key, cutoff in THRESHOLDS.items()),
            **{f"before_{key}": value for key, value in before.items()},
            **{f"after_{key}": value for key, value in after.items()},
            "fitness": float(refined.fitness),
            "inlier_rmse": float(refined.inlier_rmse),
            "refined_normalized": estimate.tolist(),
        })
        if records[-1]["before_success"] != row["success"]:
            raise ValueError(f"Before-refinement success differs from saved metrics at {entry['relative_npz']}")
        if index % 250 == 0:
            print(f"{args.method}: {index}/{len(manifest)} ({perf_counter() - start:.1f} s)", flush=True)

    before_count = sum(row["before_success"] for row in records)
    after_count = sum(row["after_success"] for row in records)
    count = len(records)
    summary = {
        "method": args.method,
        "test_manifest": str(manifest_path),
        "predictions": str(args.predictions),
        "tested": count,
        "thresholds_inclusive": THRESHOLDS,
        "refinement": {
            "estimation": "Open3D point-to-point ICP",
            "open3d_version": o3d.__version__,
            "normalized_max_correspondence_distance": CORRESPONDENCE_DISTANCE,
            "max_iterations": MAX_ITERATIONS,
            "relative_fitness": criteria.relative_fitness,
            "relative_rmse": criteria.relative_rmse,
            "points_per_cloud": POINT_COUNT,
            "point_selection": "evenly spaced deterministic indexing of the 2048 packed points",
            "initialization": "saved learned source-to-target prediction",
        },
        "before_successes": before_count,
        "after_successes": after_count,
        "before_recall_percent": 100 * before_count / count,
        "after_recall_percent": 100 * after_count / count,
        "successful_to_unsuccessful": sum(row["before_success"] and not row["after_success"] for row in records),
        "unsuccessful_to_successful": sum(not row["before_success"] and row["after_success"] for row in records),
        "no_correspondence": sum(row["fitness"] == 0.0 for row in records),
        "elapsed_seconds": perf_counter() - start,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.method}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output / f"{args.method}_per_pair.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[key for key in records[0] if key != "refined_normalized"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (args.output / f"{args.method}_refined.json").write_text(
        json.dumps([{"npz": row["npz"], "refined_normalized": row["refined_normalized"]} for row in records]),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--method", choices=("dcp", "prnet", "rpmnet", "rienet"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())
