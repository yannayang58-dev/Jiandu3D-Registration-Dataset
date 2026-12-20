"""Independent global registration by congruent triangles and robust point matching."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from audit_real_benchmark import score
from evaluate_scanned import (
    EXPECTED_COUNT, THRESHOLDS, apply_pose, model_sample, normalize_pair_points,
    read_ply_xyz, read_reference, sample, sample_fracture_pair, write_csv, write_json,
)


LANDMARKS = 32
TRIANGLES_TO_QUERY = 160
SIGNATURE_NEIGHBORS = 6
SCREEN_POINTS = 112
FINALISTS = 6
SCORE_DISTANCE = 0.08
REFINEMENT_RADII = (0.12, 0.08, 0.04)
REFINEMENT_STEPS = 8
KEEP_FRACTION = 0.8


def farthest_landmarks(points):
    points = np.asarray(points, dtype=np.float64)
    distance = np.sum((points - points.mean(axis=0)) ** 2, axis=1)
    count = min(len(points), LANDMARKS)
    indices = [int(np.argmax(distance))]
    nearest = np.sum((points - points[indices[0]]) ** 2, axis=1)
    for _ in range(count - 1):
        index = int(np.argmax(nearest))
        if nearest[index] <= 1e-14:
            break
        indices.append(index)
        nearest = np.minimum(nearest, np.sum((points - points[index]) ** 2, axis=1))
    return points[indices]


def triangle_signatures(landmarks):
    if len(landmarks) < 3:
        return np.empty((0, 3, 3)), np.empty((0, 3))
    vertices = landmarks[np.asarray(list(combinations(range(len(landmarks)), 3)))]
    edges = np.linalg.norm(vertices[:, [1, 0, 0]] - vertices[:, [2, 2, 1]], axis=2)
    area_twice = np.linalg.norm(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1)
    good = (area_twice >= 0.12 * edges.max(axis=1) ** 2) & (area_twice > 1e-10)
    vertices, edges = vertices[good], edges[good]
    order = np.argsort(edges, axis=1, kind="stable")
    return vertices[np.arange(len(vertices))[:, None], order], np.take_along_axis(edges, order, axis=1)


def fit_rigid(source, target):
    """Fit proper source-to-target transforms to one or more point correspondence sets."""
    cx, cy = source.mean(axis=-2), target.mean(axis=-2)
    x, y = source - cx[..., None, :], target - cy[..., None, :]
    left, _, right_t = np.linalg.svd(x.swapaxes(-1, -2) @ y)
    right = right_t.swapaxes(-1, -2).copy()
    left_t = left.swapaxes(-1, -2)
    sign = np.where(np.linalg.det(right @ left_t) < 0, -1.0, 1.0)
    right[..., :, -1] *= sign[..., None]
    rotation = right @ left_t
    translation = cy - (rotation @ cx[..., None])[..., 0]
    poses = np.broadcast_to(np.eye(4), rotation.shape[:-2] + (4, 4)).copy()
    poses[..., :3, :3], poses[..., :3, 3] = rotation, translation
    return poses


def propose(source, target):
    fallback = np.eye(4)
    fallback[:3, 3] = target.mean(axis=0) - source.mean(axis=0)
    sv, sd = triangle_signatures(farthest_landmarks(source))
    tv, td = triangle_signatures(farthest_landmarks(target))
    if len(sv) == 0 or len(tv) == 0:
        return fallback[None]
    order = np.argsort(sd[:, -1], kind="stable")
    chosen = order[np.linspace(0, len(order) - 1, min(TRIANGLES_TO_QUERY, len(order))).astype(int)]
    neighbors = min(SIGNATURE_NEIGHBORS, len(td))
    _, nearby = cKDTree(td).query(sd[chosen], k=list(range(1, neighbors + 1)))
    matched_source = np.repeat(sv[chosen], neighbors, axis=0)
    matched_target = tv[nearby.ravel()]
    candidate_poses = fit_rigid(matched_source, matched_target)
    return np.concatenate((fallback[None], candidate_poses))


def symmetric_scores(source, target, poses):
    source_tree, target_tree = cKDTree(source), cKDTree(target)
    rotation, translation = poses[:, :3, :3], poses[:, :3, 3]
    forward = source[None] @ rotation.swapaxes(1, 2) + translation[:, None]
    backward = (target[None] - translation[:, None]) @ rotation
    da = target_tree.query(forward)[0]
    db = source_tree.query(backward)[0]
    return 0.5 * (np.minimum(da, SCORE_DISTANCE)**2).mean(axis=1) + 0.5 * (
        np.minimum(db, SCORE_DISTANCE)**2
    ).mean(axis=1)


def refine(source, target, initial):
    tree = cKDTree(target)
    pose = initial
    for radius in REFINEMENT_RADII:
        for _ in range(REFINEMENT_STEPS):
            aligned = apply_pose(source, pose)
            forward, dst_index = tree.query(aligned)
            backward, src_index = cKDTree(aligned).query(target)
            distances = np.concatenate((forward, backward))
            source_ids = np.concatenate((np.arange(len(source)), src_index))
            target_ids = np.concatenate((dst_index, np.arange(len(target))))
            acceptable = np.flatnonzero(distances <= radius)
            count = int(KEEP_FRACTION * len(acceptable))
            if count < 12:
                break
            retained = acceptable[np.argsort(distances[acceptable], kind="stable")[:count]]
            src_set, dst_set = source[source_ids[retained]], target[target_ids[retained]]
            updated = fit_rigid(src_set, dst_set)
            converged = np.linalg.norm(updated - pose) < 1e-7
            pose = updated
            if converged:
                break
    return pose


def register(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    proposed = propose(source, target)
    initial_costs = symmetric_scores(
        model_sample(source, SCREEN_POINTS), model_sample(target, SCREEN_POINTS), proposed
    )
    shortlisted = proposed[np.argsort(initial_costs, kind="stable")[:FINALISTS]]
    refined = np.stack([refine(source, target, initial) for initial in shortlisted])
    candidates = np.concatenate((shortlisted, refined))
    costs = symmetric_scores(source, target, candidates)
    winner = int(np.argmin(costs))
    return candidates[winner], float(costs[winner]), len(proposed)


def normalize_reference(raw, center, scale):
    pose = raw.copy()
    pose[:3, 3] = (raw[:3, :3] @ center + raw[:3, 3] - center) / scale
    return pose


def meets_joint(metrics, rotation_limit=5.0):
    return bool(np.all(metrics <= [rotation_limit, 0.05, 0.05]))


def known_pose_controls(folders, seed):
    """Test recovery from known perturbations of one scan before grading different fragments."""
    rng = np.random.default_rng(seed)
    ids = (0, 12, 24, 36, 48, 60, 72, 84, 96, 107)
    angles = (0, 20, 35, 60, 85, 110, 135, 155, 170, 179)
    controls = []
    for index, angle in zip(ids, angles):
        path = folders[index] / "fracture_faces" / "fracture_A.ply"
        xyz = read_ply_xyz(path)
        base = sample(xyz, rng).astype(np.float64)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        known = np.eye(4)
        known[:3, :3] = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
        known[:3, 3] = rng.uniform(-75.0, 75.0, size=3)
        moved = apply_pose(base, known)
        source, target, center, scale = normalize_pair_points(base, moved)
        expected = normalize_reference(known, center, scale)
        recovered, _, _ = register(source, target)
        errors = score(source, recovered, expected)
        # This test checks both composition in the new coordinate frame and registration logic.
        np.testing.assert_allclose(apply_pose(source, expected), target, atol=1e-10)
        controls.append({
            "pair_id": index, "applied_rotation_deg": angle, **dict(zip(THRESHOLDS, map(float, errors))),
            "success": meets_joint(errors),
        })
    if not all(row["success"] for row in controls):
        raise RuntimeError(f"The exact known-pose controls failed: {controls}")
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260602)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folders = sorted((p for p in args.data_root.iterdir() if p.is_dir() and p.name.isdecimal()),
                     key=lambda p: int(p.name))
    if [int(p.name) for p in folders] != list(range(EXPECTED_COUNT)):
        raise ValueError(f"The run requires all {EXPECTED_COUNT} scanned pairs.")
    controls = known_pose_controls(folders, args.seed + 1)
    write_json(args.output / "known_pose_controls.json", controls)
    print(f"Known-pose controls: {len(controls)}/{len(controls)}", flush=True)

    rng = np.random.default_rng(args.seed)
    geometry, predicted = [], []
    for folder in folders:
        raw_source, raw_target, metadata = sample_fracture_pair(folder, rng)
        source, target, center, scale = normalize_pair_points(raw_source, raw_target)
        pose, cost, proposals = register(source, target)
        if not np.isfinite(pose).all():
            raise ValueError(f"Result is not finite for pair {folder.name}")
        geometry.append((source, center, scale))
        predicted.append({
            "pair_id": metadata["pair_id"], "prediction_normalized": pose.tolist(),
            "geometry_score": cost, "proposals": proposals,
        })
        if len(predicted) % 12 == 0:
            print(f"Predicted {len(predicted)}/{len(folders)} pairs", flush=True)
    write_json(args.output / "predictions_before_scoring.json", predicted)

    results = []
    for folder, pair, prediction in zip(folders, geometry, predicted):
        source, center, scale = pair
        raw, _, _ = read_reference(folder)
        reference = normalize_reference(raw, center, scale)
        pose = np.asarray(prediction["prediction_normalized"])
        metrics = score(source, pose, reference)
        results.append({
            "pair_id": int(folder.name), **dict(zip(THRESHOLDS, map(float, metrics))),
            "success": meets_joint(metrics), "joint_30deg_success": meets_joint(metrics, 30.0),
            "rotation_only_30deg_success": bool(metrics[0] <= 30.0),
        })
    values = {name: [result[name] for result in results] for name in THRESHOLDS}
    summary = {
        "total": len(results),
        "successes": sum(row["success"] for row in results),
        "successful_pair_ids": [row["pair_id"] for row in results if row["success"]],
        "joint_30deg_successes": sum(row["joint_30deg_success"] for row in results),
        "rotation_only_30deg_successes": sum(row["rotation_only_30deg_success"] for row in results),
        "mean": {key: float(np.mean(items)) for key, items in values.items()},
        "median": {key: float(np.median(items)) for key, items in values.items()},
        "known_pose_controls": len(controls),
        "strict_thresholds": THRESHOLDS,
        "scope": "All 108 different scan pairs. Candidate poses were saved before published references were read.",
        "seed": args.seed,
    }
    write_csv(args.output / "per_pair_metrics.csv", results, list(results[0]))
    write_json(args.output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
