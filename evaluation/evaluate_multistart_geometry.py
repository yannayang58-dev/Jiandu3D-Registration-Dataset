"""Fixed multistart fracture-face registration. References are loaded only after inference."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from evaluate_controls import score
from evaluate_scanned import (EXPECTED_COUNT, PACKED_POINTS, THRESHOLDS, Pair, apply_pose,
                              read_ply_xyz, read_reference, read_trainer, sample, summarize,
                              write_csv, write_json)


VOXEL = 0.03
COARSE_DISTANCE = 0.12
FINE_DISTANCES = (0.08, 0.04)
COST_CLIP = 0.08
RETAIN = 8
SPIN_ANGLES = tuple(range(0, 360, 30))
RANSAC_ITERATIONS = 40000
METHOD = "PCA + multistart FPFH-RANSAC + ICP"


@dataclass
class Geometry:
    source: np.ndarray
    target: np.ndarray
    center: np.ndarray
    scale: float


def read_geometry(folder: Path, rng: np.random.Generator) -> Geometry:
    source_path = folder / "fracture_faces" / "fracture_A.ply"
    if folder.name == "53" and not source_path.is_file():
        source_path = source_path.with_name("frature_A.ply")
    target_path = folder / "fracture_faces" / "fracture_B.ply"
    source = sample(read_ply_xyz(source_path), rng)
    target = sample(read_ply_xyz(target_path), rng)
    combined = np.concatenate([source, target])
    center = combined.mean(axis=0)
    scale = float(max(np.linalg.norm(combined - center, axis=1).max(), 1e-8))
    return Geometry((source - center) / scale, (target - center) / scale, center, scale)


def pcd(points: np.ndarray):
    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return result


def basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = points.astype(np.float64)
    center = points.mean(axis=0)
    offset = points - center
    _, axes = np.linalg.eigh(offset.T @ offset)
    axes = axes[:, ::-1].copy()
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return center, axes


def pca_hypotheses(geometry: Geometry):
    source_center, source_axes = basis(geometry.source)
    target_center, target_axes = basis(geometry.target)
    for flip in (1, -1):
        flip_plane = np.diag([1, flip, flip])
        for angle in SPIN_ANGLES:
            radians = np.deg2rad(angle)
            c, s = np.cos(radians), np.sin(radians)
            spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            rotation = target_axes @ spin @ flip_plane @ source_axes.T
            transform = np.eye(4)
            transform[:3, :3] = rotation
            transform[:3, 3] = target_center - rotation @ source_center
            yield f"pca_normal_{flip}_spin_{angle}", transform


def features(cloud):
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2.5 * VOXEL, max_nn=30))
    return o3d.pipelines.registration.compute_fpfh_feature(
        cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * VOXEL, max_nn=100))


def fpfh_hypotheses(source, target, seed: int):
    reg = o3d.pipelines.registration
    source_features, target_features = features(source), features(target)
    for attempt, mutual in enumerate((False, True, False, True)):
        o3d.utility.random.seed(seed + attempt)
        result = reg.registration_ransac_based_on_feature_matching(
            source, target, source_features, target_features, mutual, FINE_DISTANCES[0],
            reg.TransformationEstimationPointToPoint(False), 4,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             reg.CorrespondenceCheckerBasedOnDistance(FINE_DISTANCES[0])],
            reg.RANSACConvergenceCriteria(RANSAC_ITERATIONS, 0.999),
        )
        transform = np.asarray(result.transformation)
        if result.fitness > 0 and np.isfinite(transform).all():
            yield f"fpfh_mutual_{int(mutual)}_seed_{attempt}", transform


def refine(source, target, transform, distance: float, iterations: int) -> np.ndarray:
    reg = o3d.pipelines.registration
    result = reg.registration_icp(source, target, distance, transform,
                                  reg.TransformationEstimationPointToPoint(False),
                                  reg.ICPConvergenceCriteria(max_iteration=iterations))
    return np.asarray(result.transformation)


def symmetric_cost(source, target, target_tree, transform) -> float:
    transformed = apply_pose(source, transform)
    forward = target_tree.query(transformed)[0]
    reverse = cKDTree(transformed).query(target)[0]
    return float(np.sqrt(0.5 * (np.mean(np.minimum(forward, COST_CLIP) ** 2)
                                + np.mean(np.minimum(reverse, COST_CLIP) ** 2))))


def register(geometry: Geometry, seed: int) -> tuple[np.ndarray, dict]:
    source = pcd(geometry.source)
    target = pcd(geometry.target)
    source_features = source.voxel_down_sample(VOXEL)
    target_features = target.voxel_down_sample(VOXEL)
    source_coarse = source.voxel_down_sample(2 * VOXEL)
    target_coarse = target.voxel_down_sample(2 * VOXEL)
    source_xyz = np.asarray(source_coarse.points)
    target_xyz = np.asarray(target_coarse.points)
    target_coarse_tree = cKDTree(target_xyz)

    candidates = list(pca_hypotheses(geometry))
    feature_issue = None
    try:
        candidates.extend(fpfh_hypotheses(source_features, target_features, seed))
    except RuntimeError as exc:
        feature_issue = str(exc)
    coarse = []
    for name, transform in candidates:
        estimate = refine(source_coarse, target_coarse, transform, COARSE_DISTANCE, 24)
        coarse.append((symmetric_cost(source_xyz, target_xyz, target_coarse_tree, estimate), name, estimate))
    coarse.sort(key=lambda item: item[0])

    target_tree = cKDTree(geometry.target)
    ranked = []
    for coarse_cost, name, transform in coarse[:RETAIN]:
        # The final candidate can be the coarse pose or either fixed refinement step.
        for stage in range(len(FINE_DISTANCES) + 1):
            if stage:
                transform = refine(source, target, transform, FINE_DISTANCES[stage - 1], 50)
            cost = symmetric_cost(geometry.source, geometry.target, target_tree, transform)
            ranked.append((cost, name, stage, coarse_cost, transform))
    cost, name, stage, coarse_cost, transform = min(ranked, key=lambda item: item[0])
    return transform, {
        "symmetric_clipped_nn_rmse": cost, "coarse_cost": coarse_cost, "selected_hypothesis": name,
        "selected_stage": stage, "number_of_hypotheses": len(candidates), "feature_issue": feature_issue,
    }


def add_reference(folder: Path, geometry: Geometry) -> Pair:
    reference_mm, recorded, metadata = read_reference(folder)
    reference = reference_mm.copy()
    c, s = geometry.center, geometry.scale
    reference[:3, 3] = (reference_mm[:3, :3] @ c + reference_mm[:3, 3] - c) / s
    return Pair(geometry.source, geometry.target, reference, recorded, c, s, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.benchmark_output / "run_config.json").read_text(encoding="utf-8"))
    root = Path(config["data_root"])
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    ids = sorted(int(folder.name) for folder in root.iterdir() if folder.is_dir() and folder.name.isdecimal())
    if ids != list(range(EXPECTED_COUNT)):
        raise ValueError("Expected all 108 original numeric scanned pair folders")
    torch.set_num_threads(1)
    start = time.perf_counter()
    geometry_by_id = {}
    predictions = []
    for index, pair_id in enumerate(ids, start=1):
        row = {"pair_id": pair_id, "method": METHOD}
        try:
            geometry = read_geometry(root / str(pair_id), rng)
            geometry_by_id[pair_id] = geometry
            before = time.perf_counter()
            transform, info = register(geometry, seed + pair_id * 16)
            row.update(status="ok", prediction_normalized=transform.tolist(), search_info=info,
                       inference_sec=time.perf_counter() - before)
        except (OSError, ValueError, RuntimeError) as exc:
            row.update(status="inference_error", error=str(exc))
            print(f"pair {pair_id}: {exc}", flush=True)
        predictions.append(row)
        if index % 12 == 0:
            print(f"Geometry-only search {index}/{EXPECTED_COUNT} ({time.perf_counter() - start:.1f} s)", flush=True)

    # Seal all predictions before the scoring phase opens the reference files.
    write_json(output / "search_predictions_before_scoring.json", predictions)
    print("Saved all geometry-only predictions. Opening reference records for scoring.", flush=True)
    trainer = read_trainer(Path(config["trainer"]))
    rows = []
    for predicted in predictions:
        pair_id = predicted["pair_id"]
        row = {**predicted, "success": False}
        if row["status"] == "ok":
            try:
                pair = add_reference(root / str(pair_id), geometry_by_id[pair_id])
                row.update(score(pair, np.array(predicted["prediction_normalized"]), trainer,
                                 row["inference_sec"], row["search_info"]))
            except (OSError, ValueError, RuntimeError) as exc:
                row.update(status="scoring_error", error=str(exc))
                print(f"pair {pair_id} scoring: {exc}", flush=True)
        rows.append(row)
    summary = summarize(rows)
    write_json(output / "summary.json", summary)
    write_json(output / "scored_predictions.json", rows)
    write_csv(output / "per_pair_metrics.csv", rows, ["method", "pair_id", "status", "success", *THRESHOLDS,
                                                      "translation_mm", "pose_rmse_mm", "inference_sec", "error"])
    write_json(output / "config.json", {
        "method": METHOD, "data_root": str(root), "open3d_version": o3d.__version__, "seed": seed,
        "points_per_side": PACKED_POINTS, "voxel_size": VOXEL, "pca_rotation_degrees": SPIN_ANGLES,
        "fp_fh_starts": 4, "ransac_iterations": RANSAC_ITERATIONS, "coarse_distance": COARSE_DISTANCE,
        "fine_distances": FINE_DISTANCES, "cost_clip": COST_CLIP, "maximum_fine_hypotheses": RETAIN,
        "thresholds_inclusive": THRESHOLDS, "elapsed_sec": time.perf_counter() - start,
    })
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
