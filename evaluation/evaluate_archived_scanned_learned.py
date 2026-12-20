"""Use the unchanged archived training evaluator to score the packed scanned set."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from archived_code import train_Jiandu_deep_pose as trainer
from evaluate_scanned import CHECKPOINTS, EXPECTED_COUNT, THRESHOLDS, load_checkpoint, sha256, write_json


def read_reference_data(path):
    with np.load(path, allow_pickle=False) as pair:
        return (pair["transform_gt"].astype(np.float64), pair["norm_center"].astype(np.float64),
                float(pair["norm_scale"].item()))


def to_mm(matrix, center, scale):
    result = matrix.copy()
    result[:3, 3] = scale * result[:3, 3] + center - result[:3, :3] @ center
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    manifest = json.loads((args.data_root / "test_manifest.json").read_text(encoding="utf-8"))
    ids = [entry["pair_id"] for entry in manifest]
    if ids != list(range(EXPECTED_COUNT)):
        raise ValueError(f"Expected all {EXPECTED_COUNT} scanned pair IDs in order.")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    configs, summary = [], {}
    for method in CHECKPOINTS:
        model, config = load_checkpoint(method, args.checkpoint_root, trainer, device)
        configs.append(config)
        settings = SimpleNamespace(**config["saved_args"])
        dataset = trainer.JianduPoseDataset(str(args.data_root), "test",
                                            n_points=settings.n_points, random_sample=False)
        if len(dataset) != EXPECTED_COUNT:
            raise ValueError(f"Archived loader resolved {len(dataset)} rather than {EXPECTED_COUNT} pairs.")
        loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=False,
                            num_workers=0, collate_fn=trainer.collate_fn)
        estimates = []

        def capture(_module, _inputs, result):
            estimates.extend(zip(result["R"].detach().cpu(), result["t"].detach().cpu()))

        hook = model.register_forward_hook(capture)
        try:
            report = trainer.evaluate(model, loader, device, settings)
        finally:
            hook.remove()
        if len(estimates) != EXPECTED_COUNT or not all(np.isfinite(value) for value in report.values()):
            raise ValueError(f"Invalid output from archived evaluator for {method}")
        count = round(report["recall"] * EXPECTED_COUNT)
        summary[method] = {"total": EXPECTED_COUNT, "returned": len(estimates),
                          "successes": count, **report}
        per_pair = []
        for pair_id, (rotation, translation) in zip(ids, estimates):
            row = dataset[pair_id]
            work = np.eye(4)
            work[:3, :3] = rotation.numpy()
            work[:3, 3] = translation.numpy()
            reference, center, scale = read_reference_data(row["path"])
            errors = {
                "rotation_deg": trainer.rotation_geodesic_error_deg(rotation[None], row["R_gt"][None]).item(),
                "translation_normalized": (translation - row["t_gt"]).norm().item(),
                "pose_rmse_normalized": trainer.rmse_to_gt_pose(
                    row["source"][None], rotation[None], translation[None], row["R_gt"][None], row["t_gt"][None]
                ).item(),
            }
            per_pair.append({
                "pair_id": pair_id, **errors,
                "success": all(errors[key] <= threshold for key, threshold in THRESHOLDS.items()),
                "prediction_mm": to_mm(work, center, scale).tolist(),
                "reference_mm": to_mm(reference, center, scale).tolist(),
            })
        assert sum(row["success"] for row in per_pair) == count
        write_json(args.output / f"{method}_predictions.json", per_pair)
        write_json(args.output / "summary.json", summary)
        print(method, summary[method], flush=True)

    write_json(args.output / "run_config.json", {
        "trainer_sha256": sha256(Path(trainer.__file__)),
        "checkpoints": configs, "device": args.device, "split": "scanned, all 108",
        "protocol": "Unmodified archived JianduPoseDataset, checkpoint architecture and evaluate function.",
    })


if __name__ == "__main__":
    main()
