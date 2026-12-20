"""Fine-tune an archived checkpoint on wide-angle synthetic poses only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.utils.data import DataLoader

from archived_code import train_Jiandu_deep_pose as trainer
from evaluate_scanned import (
    CHECKPOINTS, EXPECTED_COUNT, load_checkpoint, normalize_pair_points, predict,
    prepare_pair, sha256, summarize, write_csv, write_json,
)


def perturb_source(source, target, rotation, translation, change):
    """Perturb the source about its centroid, then apply one shared normalization."""
    source_center = source.mean(axis=0)
    shift = source_center - change @ source_center
    moved = source @ change.T + shift
    new_rotation = rotation @ change.T
    new_translation = translation - new_rotation @ shift
    source_norm, target_norm, center, scale = normalize_pair_points(moved, target)
    new_translation = (new_rotation @ center + new_translation - center) / scale
    return source_norm, target_norm, new_rotation, new_translation, center, scale


class WidePoseDataset(trainer.JianduPoseDataset):
    def __init__(self, root, split, count, seed, augment_probability, random_sample):
        super().__init__(str(root), split, count, random_sample=random_sample)
        manifest = root / f"{split}_manifest.json"
        recorded = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if len(self.items) != len(recorded):
            raise RuntimeError(f"Manifest {manifest} has {len(recorded)} entries, but resolved {len(self.items)}")
        if any(row.get("split") != split or row.get("mode") != "fracture" for row in recorded):
            raise ValueError(f"Expected only {split} fracture records in {manifest}")
        self.seed = seed
        self.augment_probability = augment_probability
        self.epoch = 0

    def __getitem__(self, index):
        path = self.items[index]
        with np.load(path, allow_pickle=False) as item:
            source = item["source"].astype(np.float64)
            target = item["target"].astype(np.float64)
            rotation = item["R_gt"].astype(np.float64)
            translation = item["t_gt"].astype(np.float64).reshape(3)
            if str(item["split"].item()) != self.split or not bool(item["normalized"].item()):
                raise ValueError(f"Expected a normalized {self.split} array in {path}")
        rng = np.random.default_rng(np.random.SeedSequence((self.seed, self.epoch, index)))
        if rng.random() < self.augment_probability:
            change = Rotation.random(random_state=rng).as_matrix()
            source, target, rotation, translation, _, _ = perturb_source(
                source, target, rotation, translation, change
            )
        return {
            "source": torch.from_numpy(self._sample(source)),
            "target": torch.from_numpy(self._sample(target)),
            "R_gt": torch.from_numpy(rotation.astype(np.float32)),
            "t_gt": torch.from_numpy(translation.astype(np.float32)),
            "path": str(path),
        }


def validate(model, loaders, device, settings):
    return {name: trainer.evaluate(model, loader, device, settings) for name, loader in loaders.items()}


def evaluate_real(model, root, output, count, seed, device):
    folders = sorted((path for path in root.iterdir() if path.is_dir() and path.name.isdecimal()),
                     key=lambda path: int(path.name))
    if [int(folder.name) for folder in folders] != list(range(EXPECTED_COUNT)):
        raise ValueError(f"Expected all {EXPECTED_COUNT} scanned pairs under {root}")
    rng = np.random.default_rng(seed)
    results = []
    for folder in folders:
        pair = prepare_pair(folder, rng)
        results.append({"pair_id": int(folder.name), **predict(pair, model, trainer, device, count)})
        if len(results) % 18 == 0:
            print(f"Scored {len(results)}/{len(folders)} real pairs", flush=True)
    keys = ["pair_id", "status", "success", "rotation_deg", "translation_normalized", "pose_rmse_normalized",
            "pose_rmse_mm"]
    write_csv(output / "real_per_pair_metrics.csv", results, keys)
    write_json(output / "real_predictions.json", results)
    summary = summarize(results)
    write_json(output / "real_summary.json", summary)
    print("Real summary", json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-root", type=Path)
    parser.add_argument("--method", choices=CHECKPOINTS, default="dcp")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    trainer.set_seed(args.seed)
    device = torch.device(args.device)
    model, archived = load_checkpoint(args.method, args.checkpoint_root, trainer, device)
    settings = SimpleNamespace(**archived["saved_args"])
    settings.data_root = str(args.data_root)
    settings.out_dir = str(args.output)
    settings.batch_size = args.batch_size
    settings.epochs = args.epochs
    settings.seed = args.seed
    settings.amp = False

    definitions = (
        ("train", "train", args.seed, 0.75, True),
        ("ordinary_val", "val", args.seed + 1, 0.0, False),
        ("wide_val", "val", args.seed + 2, 1.0, False),
    )
    datasets = {
        label: WidePoseDataset(args.data_root, split, settings.n_points, seed, probability, train)
        for label, split, seed, probability, train in definitions
    }
    if set(datasets["train"].items) & set(datasets["wide_val"].items):
        raise RuntimeError("Training and validation file lists overlap.")
    loaders = {
        name: DataLoader(dataset, batch_size=args.batch_size, shuffle=(name == "train"),
                         num_workers=0, pin_memory=device.type == "cuda", collate_fn=trainer.collate_fn)
        for name, dataset in datasets.items()
    }
    validation = {name: loader for name, loader in loaders.items() if name != "train"}
    write_json(args.output / "run_config.json", {
        "initial_checkpoint": archived["checkpoint"], "initial_checkpoint_sha256": archived["checkpoint_sha256"],
        "model": args.method, "device": args.device, "seed": args.seed, "epochs": args.epochs,
        "normalization": "One shared centre and radius after augmenting the source only.",
        "rotation_augmentation": "Uniform SO(3) about the source centroid on 75% of training samples.",
        "selection": "Wide synthetic validation only, using the archived checkpoint-selection score.",
        "train_records": len(datasets["train"]), "validation_records": len(datasets["wide_val"]),
        "train_manifest_sha256": sha256(args.data_root / "train_manifest.json"),
        "val_manifest_sha256": sha256(args.data_root / "val_manifest.json"),
    })
    initial = validate(model, validation, device, settings)
    write_json(args.output / "initial_validation.json", initial)
    print("Initial synthetic validation", json.dumps(initial), flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=settings.lr * 0.05)
    history = []
    best_score = -float("inf")
    best_path = args.output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        datasets["train"].epoch = epoch
        train_metrics = trainer.train_one_epoch(model, loaders["train"], optimizer, None, device, settings, epoch)
        val = validate(model, validation, device, settings)
        scheduler.step()
        wide = val["wide_val"]
        score = wide["recall"] - 0.01 * wide["R_error"] - 0.1 * wide["t_error"]
        history.append({"epoch": epoch, "train": train_metrics, "validation": val, "selection_score": score})
        write_json(args.output / "history.json", history)
        print(f"Epoch {epoch} synthetic validation " + json.dumps(val), flush=True)
        if score > best_score:
            best_score = score
            trainer.save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_score, settings, val)
    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model"], strict=True)
    write_json(args.output / "selected_validation.json", {"epoch": best["epoch"], **best["metrics"]})
    if args.real_root is not None:
        evaluate_real(model, args.real_root, args.output, settings.n_points, args.seed, device)


if __name__ == "__main__":
    main()
