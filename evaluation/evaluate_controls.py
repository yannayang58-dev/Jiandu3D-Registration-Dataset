"""Run the two archived traditional controls using the scanned benchmark's inputs."""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path

import torch
import numpy as np
import open3d as o3d

from evaluate_scanned import (EXPECTED_COUNT, THRESHOLDS, prepare_pair, read_trainer, sha256,
                              summarize, to_mm, write_csv, write_json)


CONTROL_FUNCTIONS = {
    "make_pcd", "is_valid_T", "estimate_normals", "preprocess", "compute_fpfh", "centroid_init",
    "adaptive_corr_list", "run_icp", "run_fgr_icp", "run_fpfh_ransac_icp",
}
CONTROL_SETTINGS = {"VOXEL_SIZE", "ICP_MAX_CORR", "GLOBAL_MAX_CORR", "FGR_MAX_CORR", "ICP_ITERS"}
CONTROLS = {"fgr_icp": "run_fgr_icp", "fpfh_ransac_icp": "run_fpfh_ransac_icp"}


def load_archived_functions(path: Path):
    """Load the fixed functions and settings without running the single-case script."""
    source = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    statements, settings = [], {}
    for node in source.body:
        if isinstance(node, ast.FunctionDef) and node.name in CONTROL_FUNCTIONS:
            statements.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in CONTROL_SETTINGS:
                    settings[target.id] = ast.literal_eval(node.value)
    if set(settings) != CONTROL_SETTINGS or {node.name for node in statements} != CONTROL_FUNCTIONS:
        raise ValueError("Archived setup does not contain the expected control functions and settings")
    scope = {"np": np, "o3d": o3d, **settings}
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(path), "exec"), scope)
    return scope, settings


def load_archived_controls(path: Path):
    scope, settings = load_archived_functions(path)
    return {method: scope[function] for method, function in CONTROLS.items()}, settings


def score(pair, prediction: np.ndarray, trainer, elapsed: float, metadata: dict) -> dict:
    source = torch.from_numpy(pair.source)[None]
    reference = torch.as_tensor(pair.reference, dtype=torch.float32)[None]
    estimate = torch.tensor(prediction, dtype=torch.float32)[None]
    rotation, translation = estimate[:, :3, :3], estimate[:, :3, 3]
    reference_rotation, reference_translation = reference[:, :3, :3], reference[:, :3, 3]
    with torch.inference_mode():
        rotation_error = trainer.rotation_geodesic_error_deg(rotation, reference_rotation).item()
        translation_error = (translation - reference_translation).norm(dim=1).item()
        pose_rmse = trainer.rmse_to_gt_pose(source, rotation, translation, reference_rotation, reference_translation).item()
    metrics = {
        "rotation_deg": rotation_error, "translation_normalized": translation_error, "pose_rmse_normalized": pose_rmse,
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("The control returned nonfinite metrics")
    prediction_mm, reference_mm = to_mm(prediction, pair), to_mm(pair.reference, pair)
    return {
        **metrics, "status": "ok", "success": all(metrics[k] <= v for k, v in THRESHOLDS.items()),
        "inference_sec": elapsed, "control_info": metadata,
        "translation_mm": float(np.linalg.norm(prediction_mm[:3, 3] - reference_mm[:3, 3])),
        "pose_rmse_mm": float(pose_rmse * pair.scale),
        "prediction_normalized": prediction.tolist(), "prediction_mm": prediction_mm.tolist(),
        "reference_normalized": pair.reference.tolist(), "reference_mm": reference_mm.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-output", required=True, type=Path)
    parser.add_argument("--visual-script", required=True, type=Path)
    args = parser.parse_args()
    output = args.benchmark_output.resolve()
    learning_config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
    input_audit = json.loads((output / "input_audit.json").read_text(encoding="utf-8"))
    root = Path(learning_config["data_root"])
    trainer = read_trainer(Path(learning_config["trainer"]))
    runner, settings = load_archived_controls(args.visual_script)
    seed = learning_config["seed"]
    rng = np.random.default_rng(seed)
    ids = [row["pair_id"] for row in input_audit]
    if ids != list(range(EXPECTED_COUNT)):
        raise ValueError("Controls require the exact all-108 input audit")
    torch.set_num_threads(1)
    all_rows = {key: [] for key in runner}
    for index, entry in enumerate(input_audit, start=1):
        pair_id = entry["pair_id"]
        pair = None
        if entry["status"] == "ok":
            pair = prepare_pair(root / str(pair_id), rng)
            if (pair.scale != entry["normalization_scale"]
                or not np.array_equal(pair.center, np.array(entry["normalization_center"]))):
                raise ValueError(f"Samples changed relative to the frozen benchmark for pair {pair_id}")
        for method, function in runner.items():
            row = {"method": method, "pair_id": pair_id, "success": False}
            if pair is None:
                row.update(status="input_error", error=entry["error"])
            else:
                try:
                    o3d.utility.random.seed(seed + pair_id)
                    start = time.perf_counter()
                    transform, details = function(pair.source, pair.target)
                    elapsed = time.perf_counter() - start
                    if not np.isfinite(transform).all():
                        raise ValueError("The control returned a nonfinite pose")
                    details = {key: value if not isinstance(value, float) or np.isfinite(value) else None
                               for key, value in details.items()}
                    row.update(score(pair, transform, trainer, elapsed, details))
                except (ValueError, RuntimeError) as exc:
                    row.update(status="inference_error", error=str(exc))
                    print(f"{method}, pair {pair_id}: {exc}", flush=True)
            all_rows[method].append(row)
        if index % 12 == 0:
            print(f"Open3D controls: {index}/{len(ids)} pairs", flush=True)
    summaries = {key: summarize(rows) for key, rows in all_rows.items()}
    for method, rows in all_rows.items():
        write_json(output / f"{method}_predictions.json", rows)
    write_json(output / "control_summary.json", summaries)
    write_json(output / "control_config.json", {
        "archived_source": str(args.visual_script.resolve()), "archived_source_sha256": sha256(args.visual_script),
        "settings": settings, "functions": CONTROLS, "open3d_version": o3d.__version__,
        "open3d_seed_rule": "benchmark seed plus numeric pair ID", "input": "shared 2048-point normalized fracture pairs",
    })
    write_csv(output / "control_per_pair_metrics.csv", [row for rows in all_rows.values() for row in rows],
              ["method", "pair_id", "status", "success", *THRESHOLDS, "translation_mm", "pose_rmse_mm", "inference_sec", "error"])
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
