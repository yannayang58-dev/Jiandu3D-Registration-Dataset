"""Evaluate geometry-initialized registration and frozen residual models on the scanned pairs."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from audit_real_benchmark import score
from evaluate_controls import load_archived_functions
from evaluate_scanned import (
    CHECKPOINTS, EXPECTED_COUNT, THRESHOLDS, apply_pose, load_checkpoint,
    model_sample, normalize_pair_points, read_reference, read_trainer,
    sample_fracture_pair, sha256, summarize, write_csv, write_json,
)


TRIM_FRACTION = 0.8  # The archived training configuration uses this keep fraction.
SCREEN_POINTS = 512
ICP_CANDIDATES = 4
COARSE_METHOD = "pca_icp"


def signed_axis_rotations():
    for axes in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            rotation = np.eye(3)[:, axes] * signs
            if np.linalg.det(rotation) > 0:
                yield rotation


def principal_axes(points, center):
    centered = points - center
    _, axes = np.linalg.eigh(centered.T @ centered)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return axes


def centered_pose(rotation, source_center, target_center):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = target_center - rotation @ source_center
    return pose


def geometry_score(source, target):
    """Return a symmetric trimmed squared nearest-neighbour score for a rigid pose."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_tree, target_tree = cKDTree(source), cKDTree(target)

    def evaluate(pose):
        rotation, translation = pose[:3, :3], pose[:3, 3]
        forward = target_tree.query(apply_pose(source, pose))[0]
        backward = source_tree.query((target - translation) @ rotation)[0]
        means = []
        for distances in (forward, backward):
            retained = max(1, int(TRIM_FRACTION * len(distances)))
            closest = np.partition(distances, retained - 1)[:retained]
            means.append(np.mean(closest**2))
        return float(np.mean(means))

    return evaluate


def initialize(source, target, icp):
    """Rank proper PCA hypotheses, then locally refine the best geometric matches."""
    source_center = source.astype(np.float64).mean(axis=0)
    target_center = target.astype(np.float64).mean(axis=0)
    source_axes = principal_axes(source, source_center)
    target_axes = principal_axes(target, target_center)
    rotations = [np.eye(3)] + [
        target_axes @ permutation @ source_axes.T for permutation in signed_axis_rotations()
    ]
    candidates = [centered_pose(rotation, source_center, target_center) for rotation in rotations]
    quick_score = geometry_score(model_sample(source, SCREEN_POINTS), model_sample(target, SCREEN_POINTS))
    full_score = geometry_score(source, target)
    shortlist = sorted(candidates, key=quick_score)[:ICP_CANDIDATES]
    refined = [icp(source, target, init=pose)[0] for pose in shortlist]
    return min(shortlist + refined, key=full_score), full_score


def compose_local_residual(coarse, local_rotation, local_translation, center, scale):
    residual = np.eye(4)
    residual[:3, :3] = local_rotation
    residual[:3, 3] = scale * local_translation + center - local_rotation @ center
    return residual @ coarse


def predict_residual(model, count, device, coarse, source, target, center, scale):
    source_array = np.ascontiguousarray(model_sample(source, count), dtype=np.float32)
    target_array = np.ascontiguousarray(model_sample(target, count), dtype=np.float32)
    with torch.inference_mode():
        pose = model(torch.from_numpy(source_array)[None].to(device),
                     torch.from_numpy(target_array)[None].to(device))
    rotation = pose["R"][0].cpu().numpy().astype(np.float64)
    translation = pose["t"][0].cpu().numpy().astype(np.float64)
    return compose_local_residual(coarse, rotation, translation, center, scale)


def in_mm(pose, center, scale):
    raw = pose.copy()
    raw[:3, 3] = scale * pose[:3, 3] + center - pose[:3, :3] @ center
    return raw


def evaluate_pair(folder, rng, models, device, icp):
    raw_source, raw_target, metadata = sample_fracture_pair(folder, rng)
    source, target, center, scale = normalize_pair_points(raw_source, raw_target)
    started = time.perf_counter()
    coarse, geometric_score = initialize(source, target, icp)
    base_loss = geometric_score(coarse)
    coarse_time = time.perf_counter() - started
    estimates = {COARSE_METHOD: (coarse, len(source), False, base_loss, coarse_time)}

    prealigned = apply_pose(source, coarse)
    local_src, local_tgt, local_center, local_scale = normalize_pair_points(prealigned, target)
    for method, (model, config) in models.items():
        started = time.perf_counter()
        count = config["saved_args"]["n_points"]
        candidate = predict_residual(model, count, device, coarse, local_src, local_tgt,
                                     local_center, local_scale)
        candidate_loss = geometric_score(candidate) if np.isfinite(candidate).all() else float("inf")
        keep = bool(candidate_loss < base_loss)
        elapsed = coarse_time + time.perf_counter() - started
        estimates[method] = (candidate if keep else coarse, count, keep,
                             candidate_loss if keep else base_loss, elapsed)

    # The reference file is first read after all estimates for the pair have been selected.
    reference_mm, _, _ = read_reference(folder)
    reference = reference_mm.copy()
    reference[:3, 3] = (reference[:3, :3] @ center + reference[:3, 3] - center) / scale
    results = []
    for method, (prediction, count, accepted, loss, elapsed) in estimates.items():
        errors = score(model_sample(source, count), prediction, reference)
        metrics = dict(zip(THRESHOLDS, map(float, errors)))
        prediction_mm = in_mm(prediction, center, scale)
        results.append({
            "method": method, "pair_id": metadata["pair_id"], "status": "ok", **metrics,
            "success": all(metrics[metric] <= limit for metric, limit in THRESHOLDS.items()),
            "translation_mm": float(np.linalg.norm(prediction_mm[:3, 3] - reference_mm[:3, 3])),
            "pose_rmse_mm": float(errors[2] * scale),
            "residual_accepted": accepted, "coarse_geometry_score": base_loss,
            "geometry_score": loss, "inference_sec": elapsed,
            "prediction_normalized": prediction.tolist(), "prediction_mm": prediction_mm.tolist(),
            "reference_normalized": reference.tolist(), "reference_mm": reference_mm.tolist(),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--visual-script", default=Path(__file__).parent / "archived_code" / "visual.py", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", default=20260602, type=int)
    args = parser.parse_args()
    pair_ids = sorted(int(path.name) for path in args.data_root.iterdir() if path.is_dir() and path.name.isdecimal())
    if pair_ids != list(range(EXPECTED_COUNT)):
        raise ValueError(f"Expected the {EXPECTED_COUNT} scanned pair directories, found {pair_ids}")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    trainer_path = args.checkpoint_root / "train_Jiandu_deep_pose.py"
    trainer = read_trainer(trainer_path)
    models = {method: load_checkpoint(method, args.checkpoint_root, trainer, device) for method in CHECKPOINTS}
    archived, icp_settings = load_archived_functions(args.visual_script)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    result_by_method = {method: [] for method in (COARSE_METHOD, *models)}
    print(f"Evaluating {len(pair_ids)} scanned pairs on {device}.", flush=True)
    for pair_id in pair_ids:
        rows = evaluate_pair(args.data_root / str(pair_id), rng, models, device, archived["run_icp"])
        for row in rows:
            result_by_method[row["method"]].append(row)
        if (pair_id + 1) % 9 == 0:
            print(f"{pair_id + 1}/{len(pair_ids)} pairs", flush=True)

    flattened = []
    results = []
    for method, rows in result_by_method.items():
        aggregate = summarize(rows)
        results.append({
            "method": method, "total": len(rows), "successes": aggregate["registration_successes"],
            "recall_percent": aggregate["recall_percent"],
            **{f"mean_{key}": aggregate["mean"][key] for key in THRESHOLDS},
            "residuals_accepted": sum(row["residual_accepted"] for row in rows),
        })
        write_json(args.output / f"{method}_predictions.json", rows)
        flattened.extend(rows)
    write_csv(args.output / "summary.csv", results, list(results[0]))
    write_csv(args.output / "per_pair_metrics.csv", flattened,
              ["method", "pair_id", "status", "success", *THRESHOLDS, "translation_mm", "pose_rmse_mm",
               "coarse_geometry_score", "geometry_score", "residual_accepted", "inference_sec"])
    write_json(args.output / "config.json", {
        "study_role": "Exploratory follow-up to the direct transfer benchmark",
        "data_root": str(args.data_root), "device": args.device, "seed": args.seed,
        "reference_use": "Scoring only. Read after all poses were selected for each pair.",
        "registration": "Centroid alignment and 24 proper signed PCA permutations; shortlist and archived ICP",
        "screen_points_per_side": SCREEN_POINTS, "candidate_count": ICP_CANDIDATES,
        "trimmed_fraction": TRIM_FRACTION,
        "residual_policy": "Accept when the symmetric trimmed geometry score decreases.",
        "metrics_frame": "Original shared pair-normalized coordinates",
        "success_thresholds": THRESHOLDS, "icp_settings": icp_settings,
        "icp_sha256": sha256(args.visual_script), "trainer_sha256": sha256(trainer_path),
        "checkpoints": [configuration for _, configuration in models.values()],
    })
    for row in results:
        print(row, flush=True)


if __name__ == "__main__":
    main()
