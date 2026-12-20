"""Register the annotated fracture surfaces using independent whole-fragment geometry."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from audit_real_benchmark import score
from evaluate_controls import load_archived_functions
from evaluate_scanned import (
    EXPECTED_COUNT, THRESHOLDS, apply_pose, model_sample, normalize_pair_points,
    read_ply_xyz, read_reference, sample_fracture_pair, sha256, write_csv, write_json,
)
from evaluate_scanned_coarse_to_fine import (
    centered_pose, geometry_score, in_mm, principal_axes, signed_axis_rotations,
)


BODY_POINTS = 4096
SCREEN_POINTS = 512
ICP_CANDIDATES = 8
ROLL_STEP_DEG = 30


@dataclass
class Fragment:
    face: np.ndarray
    body: np.ndarray
    center: np.ndarray
    face_axes: np.ndarray
    body_axes: np.ndarray
    outward: np.ndarray
    interior: np.ndarray
    rim: np.ndarray
    face_radius: float
    confidence: float
    frame_support: float


def fragment_geometry(face, body):
    face = np.asarray(face, dtype=np.float64)
    body = np.asarray(body, dtype=np.float64)
    center = face.mean(axis=0)
    face_axes = principal_axes(face, center)
    body_center = body.mean(axis=0)
    body_axes = principal_axes(body, body_center)
    normal = face_axes[:, 0]
    if np.dot(normal, center - body_center) < 0:
        normal = -normal
    depth = (center - body) @ normal
    eigenvalues = np.var((face - center) @ face_axes, axis=0)
    radius = float(np.sqrt(eigenvalues[1:].sum()))
    flatness = 1.0 - eigenvalues[0] / max(eigenvalues[1], 1e-8)
    confidence = float(
        np.clip(flatness, 0.0, 1.0)
        * np.clip(np.median(depth) / max(radius, 1e-8), 0.0, 1.0)
    )
    order = np.argsort(depth, kind="stable")
    interior = body[order[len(order) // 2:]]
    rim = body[np.argsort(np.abs(depth), kind="stable")[:SCREEN_POINTS]]
    own_face_distance = float(np.median(cKDTree(body).query(model_sample(face, SCREEN_POINTS))[0]))
    # An annotated patch and its own full fragment should occupy the same local frame.
    # Weaken body cues continuously when the released coordinates do not support that assumption.
    frame_support = 1.0 / (1.0 + (own_face_distance / max(radius, 1e-8)) ** 2)
    return Fragment(face, body, center, face_axes, body_axes, normal, interior, rim, radius, confidence, frame_support)


def contact_frame(fragment):
    tangent = fragment.face_axes[:, 2]
    return np.column_stack((tangent, np.cross(fragment.outward, tangent), fragment.outward))


def candidates(source, target):
    rotations = [np.eye(3)]
    for basis in ("face_axes", "body_axes"):
        src, tgt = getattr(source, basis), getattr(target, basis)
        rotations.extend(tgt @ p @ src.T for p in signed_axis_rotations())
    src, tgt = contact_frame(source), contact_frame(target)
    opposite_normals = np.diag([1.0, -1.0, -1.0])
    for angle in range(0, 360, ROLL_STEP_DEG):
        roll = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        rotations.append(tgt @ roll @ opposite_normals @ src.T)
    return [centered_pose(rotation, source.center, target.center) for rotation in rotations]


def body_score(source, target):
    radius = max(0.5 * (source.face_radius + target.face_radius), 1e-8)
    confidence = source.confidence * target.confidence
    frame_support = source.frame_support * target.frame_support
    tangent_plane = target.face_axes[:, 1:]
    dst_rim = (target.rim - target.center) @ tangent_plane
    dst_tree = cKDTree(dst_rim)
    # The own face plane separates deep body points from the contact zone.
    clearance = 0.25 * radius

    def evaluate(pose):
        rotation, translation = pose[:3, :3], pose[:3, 3]
        normal_alignment = float(np.dot(rotation @ source.outward, target.outward))
        normal_loss = 0.5 * (1.0 + np.clip(normal_alignment, -1.0, 1.0))
        source_on_target_side = (apply_pose(source.interior, pose) - target.center) @ target.outward
        target_on_source_side = ((target.interior - translation) @ rotation - source.center) @ source.outward
        wrong_side = np.concatenate((source_on_target_side, target_on_source_side))
        wrong_depth = np.clip((-wrong_side - clearance) / radius, 0.0, 1.0)
        sidedness_loss = np.mean(wrong_depth**2)

        src_rim = (apply_pose(source.rim, pose) - target.center) @ tangent_plane
        src_tree = cKDTree(src_rim)
        forward = np.minimum(dst_tree.query(src_rim)[0], radius)
        reverse = np.minimum(src_tree.query(dst_rim)[0], radius)
        rim_loss = 0.5 * (np.mean(forward**2) + np.mean(reverse**2))
        return float(frame_support * (
            0.25 * rim_loss + confidence * radius**2 * (0.10 * normal_loss + 0.25 * sidedness_loss)
        ))

    return evaluate


def register(source, target, icp):
    priors = body_score(source, target)
    rough = geometry_score(model_sample(source.face, SCREEN_POINTS), model_sample(target.face, SCREEN_POINTS))
    exact = geometry_score(source.face, target.face)
    pool = sorted(candidates(source, target), key=lambda pose: rough(pose) + priors(pose))[:ICP_CANDIDATES]
    pool += [icp(source.face, target.face, init=pose)[0] for pose in pool]
    ranking = sorted(((exact(pose) + priors(pose), i) for i, pose in enumerate(pool)))
    best_score, index = ranking[0]
    return pool[index], best_score, len(pool), pool


def read_body(folder, tag, rng, center, scale):
    points = read_ply_xyz(folder / "fragments" / f"fragment_{tag}.ply")
    if len(points) > BODY_POINTS:
        points = points[rng.choice(len(points), BODY_POINTS, replace=False)]
    return (points - center) / scale


def known_pose_check(icp):
    """Verify the blind alignment on fresh asymmetric broken-strip controls."""
    rng = np.random.default_rng(1831)
    output = []
    for pair_id, angle in enumerate((0, 40, 90, 110, 130, 145, 160, 170, 175, 179, 155, 115)):
        def cut(x, z):
            return 0.22 * x + 0.40 * np.sin(0.8 * x + 0.6 * z) + 0.10 * x * z

        def samples(side):
            x = rng.uniform(-6.0, 6.0, 2048)
            z = rng.uniform(-1.2, 1.6, 2048) + 0.035 * x
            y = cut(x, z) + side * 0.08 + rng.normal(0.0, 0.04, len(x))
            face = np.column_stack((x, y, z))
            perimeter = rng.integers(0, 4, BODY_POINTS)
            x = rng.uniform(-6.0, 6.0, BODY_POINTS)
            z = rng.uniform(-1.2, 1.6, BODY_POINTS)
            x[perimeter == 0], x[perimeter == 1] = -6.0, 6.0
            z[perimeter == 2], z[perimeter == 3] = -1.2, 1.6
            z += 0.035 * x
            y = cut(x, z) + side * rng.uniform(0.1, 33.0 if side < 0 else 41.0, BODY_POINTS)
            return face, np.column_stack((x, y, z))

        fa, ba = samples(-1)
        fb, bb = samples(1)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        reference = np.eye(4)
        reference[:3, :3] = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix()
        reference[:3, 3] = rng.uniform(-15.0, 15.0, 3)
        inverse = np.linalg.inv(reference)
        fa, ba = apply_pose(fa, inverse), apply_pose(ba, inverse)
        src, dst, center, scale = normalize_pair_points(fa, fb)
        estimate, _, _, _ = register(fragment_geometry(src, (ba - center) / scale),
                                     fragment_geometry(dst, (bb - center) / scale), icp)
        reference[:3, 3] = (reference[:3, :3] @ center + reference[:3, 3] - center) / scale
        RE, TE, RMSE = map(float, score(src, estimate, reference))
        output.append({"pair_id": pair_id, "rotation_in_deg": angle, "rotation_deg": RE,
                       "translation_normalized": TE, "pose_rmse_normalized": RMSE,
                       "success": RE <= 5.0 and TE <= .05 and RMSE <= .05})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--visual-script", default=Path(__file__).parent / "archived_code" / "visual.py", type=Path)
    parser.add_argument("--seed", default=20260602, type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folders = sorted((path for path in args.data_root.iterdir() if path.is_dir() and path.name.isdecimal()),
                     key=lambda path: int(path.name))
    if [int(path.name) for path in folders] != list(range(EXPECTED_COUNT)):
        raise ValueError(f"Expected all {EXPECTED_COUNT} scanned pairs")
    archived, settings = load_archived_functions(args.visual_script)
    icp = archived["run_icp"]
    controls = known_pose_check(icp)
    write_json(args.output / "synthetic_controls.json", controls)
    print(f"Synthetic known-pose controls: {sum(row['success'] for row in controls)}/{len(controls)}.",
          flush=True)

    fracture_rng = np.random.default_rng(args.seed)
    body_rng = np.random.default_rng(args.seed + 1)
    inputs, predictions = {}, []
    for folder in folders:
        fs, ft, metadata = sample_fracture_pair(folder, fracture_rng)
        source, target, center, scale = normalize_pair_points(fs, ft)
        bs, bt = (read_body(folder, tag, body_rng, center, scale) for tag in ("A", "B"))
        source_fragment = fragment_geometry(source, bs)
        target_fragment = fragment_geometry(target, bt)
        pose, objective, candidate_count, refined_pool = register(source_fragment, target_fragment, icp)
        inputs[folder.name] = (source, center, scale)
        predictions.append({
            "pair_id": metadata["pair_id"], "geometry_score": objective,
            "candidate_count": candidate_count, "prediction_normalized": pose.tolist(),
            "prediction_mm": in_mm(pose, center, scale).tolist(),
            "body_frame_support": [source_fragment.frame_support, target_fragment.frame_support],
            "candidates_normalized": [candidate.tolist() for candidate in refined_pool],
        })
        if len(predictions) % 12 == 0:
            print(f"Predicted {len(predictions)}/{len(folders)} pairs", flush=True)
    # Persist all geometry-only outputs before opening any scanned reference matrices.
    write_json(args.output / "predictions_before_scoring.json", predictions)

    measurements = []
    for predicted, folder in zip(predictions, folders):
        source, center, scale = inputs[folder.name]
        original, _, _ = read_reference(folder)
        reference = original.copy()
        reference[:3, 3] = (original[:3, :3] @ center + original[:3, 3] - center) / scale
        metrics = dict(zip(THRESHOLDS, map(float, score(source, np.array(predicted["prediction_normalized"]), reference))))
        meets = all(metrics[name] <= threshold for name, threshold in THRESHOLDS.items())
        # A retrospective diagnostic only; this value never selects the reported prediction.
        possible = any(
            np.all(score(source, np.array(pose), reference) <= list(THRESHOLDS.values()))
            for pose in predicted["candidates_normalized"]
        )
        measurements.append({
            "pair_id": predicted["pair_id"], **metrics, "success": meets,
            "hypotheses_contain_a_successful_pose": bool(possible),
        })
    summary = {
        "pairs": len(measurements), "successes": sum(row["success"] for row in measurements),
        "successful_pair_ids": [row["pair_id"] for row in measurements if row["success"]],
        "pairs_with_success_in_hypotheses_diagnostic": sum(
            row["hypotheses_contain_a_successful_pose"] for row in measurements
        ),
        "mean": {name: float(np.mean([row[name] for row in measurements])) for name in THRESHOLDS},
        "thresholds_inclusive": THRESHOLDS,
        "protocol": "Exploratory full-fragment geometry study after inspecting the direct-transfer benchmark.",
        "reference_use": "All real predictions were persisted before references were loaded. The ranking never uses them.",
        "seed": args.seed, "icp_settings": settings, "icp_sha256": sha256(args.visual_script),
    }
    write_csv(args.output / "per_pair_metrics.csv", measurements, list(measurements[0]))
    write_json(args.output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
