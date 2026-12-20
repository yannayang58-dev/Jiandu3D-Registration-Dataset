"""Replay the historical 12-case setup with the published synthetic test arrays."""

import argparse
import ast
import csv
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import open3d as o3d
import torch

from evaluate_scanned import load_checkpoint, read_trainer


CASES = (
    ("Trans_0", "transverse", "00054_B"), ("Trans_1", "transverse", "00798_B"),
    ("Trans_2", "transverse", "02041_B"), ("Long_0", "longitudinal", "00030_B"),
    ("Long_1", "longitudinal", "00870_M"), ("Long_2", "longitudinal", "02299_M"),
    ("Oblique_0", "oblique", "00053_B"), ("Oblique_1", "oblique", "00791_B"),
    ("Oblique_2", "oblique", "01160_B"), ("Mix_0", "mixed", "00041_B"),
    ("Mix_1", "mixed", "00000_B"), ("Mix_2", "mixed", "00821_B"),
)

CONTROL_FUNCTIONS = {
    "make_pcd", "is_valid_T", "estimate_normals", "preprocess", "compute_fpfh",
    "centroid_init", "adaptive_corr_list", "run_icp", "run_gicp", "run_fgr_icp",
    "run_fpfh_ransac_icp", "sample_points", "apply_T", "rotation_error_deg",
    "translation_error", "pose_rmse",
}
SETTINGS = {"VOXEL_SIZE", "ICP_MAX_CORR", "GICP_MAX_CORR", "GLOBAL_MAX_CORR",
            "FGR_MAX_CORR", "ICP_ITERS"}


def read_visual_functions(path):
    module = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    scopes = {"np": np, "o3d": o3d}
    functions = []
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in CONTROL_FUNCTIONS:
            functions.append(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in SETTINGS:
                    scopes[target.id] = ast.literal_eval(node.value)
    if {function.name for function in functions} != CONTROL_FUNCTIONS or not SETTINGS <= scopes.keys():
        raise ValueError("Cannot identify all functions and fixed settings in the selected-case script")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scopes)
    return scopes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer_path = Path(__file__).resolve().parent / "archived_code" / "train_Jiandu_deep_pose.py"
    trainer = read_trainer(trainer_path)
    archived = read_visual_functions(Path(__file__).parent / "archived_code" / "visual.py")
    learned = {
        name: load_checkpoint(name, args.checkpoints, trainer, device)
        for name in ("dcp", "prnet", "rpmnet", "rienet", "prnet2048")
    }
    traditional = {
        "icp": archived["run_icp"], "gicp": archived["run_gicp"],
        "fgr_icp": archived["run_fgr_icp"], "fpfh_ransac_icp": archived["run_fpfh_ransac_icp"],
    }

    rows = []
    for case, category, sample in CASES:
        npz_path = args.dataset / "test" / category / f"sample_{sample}_to_A.npz"
        with np.load(npz_path, allow_pickle=False) as data:
            source, target, reference = [data[key].astype(np.float64)
                                         for key in ("source", "target", "transform_gt")]

        estimates = {}
        for name, fn in traditional.items():
            o3d.utility.random.seed(0)
            estimates[name], _ = fn(source, target)

        for name, (model, config) in learned.items():
            count = config["saved_args"]["n_points"]
            sampled = [archived["sample_points"](points, count, seed)
                       for points, seed in ((source, 123), (target, 456))]
            with torch.inference_mode():
                prediction = model(*(torch.from_numpy(points)[None].to(device) for points in sampled))
            pose = np.eye(4)
            pose[:3, :3] = prediction["R"][0].cpu().numpy()
            pose[:3, 3] = prediction["t"][0].cpu().numpy()
            estimates[name] = pose

        for method, estimate in estimates.items():
            metrics = [
                archived["rotation_error_deg"](estimate, reference),
                archived["translation_error"](estimate, reference),
                archived["pose_rmse"](source, estimate, reference),
            ]
            if not np.isfinite(metrics).all():
                raise ValueError(f"Nonfinite metrics for {case}, {method}")
            rows.append((case, category, npz_path.name, method, *metrics))
        print(case, npz_path.name, flush=True)

    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "category", "npz", "method", "rotation_deg",
                         "translation_normalized", "pose_rmse_normalized"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
