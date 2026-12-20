"""Evaluate frozen checkpoints on packed synthetic test NPZs, with a fixture smoke mode."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import numpy as np

from evaluate_scanned import (CHECKPOINTS, PACKED_POINTS, THRESHOLDS, Pair, load_checkpoint,
                              predict, read_trainer, sha256, summarize, write_csv, write_json)


def find_npz(entry: dict, data_root: Path) -> Path:
    declared = entry.get("npz")
    if declared:
        path = Path(declared)
        if path.is_file():
            return path
    relative = entry.get("relative_npz")
    if relative:
        path = data_root.parent / relative.replace("\\", "/")
        if path.is_file():
            return path
    raise FileNotFoundError(f"Published manifest points to an unavailable NPZ: {entry}")


def read_npz(path: Path):
    with np.load(path, allow_pickle=False) as data:
        source = data["source"].astype(np.float32)
        target = data["target"].astype(np.float32)
        reference = data["transform_gt"].astype(np.float64)
        center = data["norm_center"].astype(np.float64)
        scale = float(data["norm_scale"].item())
        metadata = {key: str(data[key].item()) for key in ("category", "sample_id", "split", "mode", "pair_type")}
        if data["normalized"].item() != 1 or metadata["split"] != "test" or metadata["mode"] != "fracture":
            raise ValueError(f"Expected a normalised fracture-surface test NPZ: {path}")
    if (source.shape != (PACKED_POINTS, 3) or target.shape != (PACKED_POINTS, 3)
        or reference.shape != (4, 4) or center.shape != (3,) or not np.isfinite(scale) or scale <= 0):
        raise ValueError(f"Unexpected packed array shape or scale: {path}")
    metadata["npz"] = str(path)
    return Pair(source, target, reference, reference, center, scale, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-root", type=Path, help="Published fracture directory containing test_manifest.json")
    source.add_argument("--fixture-root", type=Path, help="Directory containing the 12 archived test fixtures")
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=CHECKPOINTS, default=list(CHECKPOINTS))
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true", help="Retain completed method outputs for these exact inputs")
    args = parser.parse_args()
    checkpoint_root, output = args.checkpoint_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    trainer_path = Path(__file__).resolve().parent / "archived_code" / "train_Jiandu_deep_pose.py"
    trainer = read_trainer(trainer_path)
    device = torch.device(args.device)
    if args.fixture_root:
        files = sorted(args.fixture_root.resolve().glob("sample_*.npz"))
        dataset_role = "archived_selected_cases_smoke_test"
        expected = args.expected_count or 12
    else:
        data_root = args.data_root.resolve()
        manifest = json.loads((data_root / "test_manifest.json").read_text(encoding="utf-8-sig"))
        files = [find_npz(record, data_root) for record in manifest]
        dataset_role = "published_full_synthetic_test"
        expected = args.expected_count or 1835
    if len(files) != expected:
        raise ValueError(f"Expected {expected} test pairs but found {len(files)}")
    summary_path = output / "summary.json"
    config_path = output / "run_config.json"
    if args.resume and summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous["dataset_role"] != dataset_role:
            raise ValueError("Cannot resume a different synthetic evaluation")
        summaries = previous["methods"]
    else:
        summaries = {}
    base_config = {
        "dataset_role": dataset_role, "trainer": str(trainer_path), "trainer_sha256": sha256(trainer_path),
        "thresholds_inclusive": THRESHOLDS, "input_files": [str(path) for path in files],
        "torch_version": torch.__version__, "device": str(device),
    }
    configs = {}
    if args.resume and config_path.is_file():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if any(old[key] != value for key, value in base_config.items()):
            raise ValueError("Cannot resume with a different trainer, device, or test manifest")
        configs = {record["method"]: record for record in old["methods"]}

    for method in args.models:
        model, config = load_checkpoint(method, checkpoint_root, trainer, device)
        saved_path = output / f"{method}_predictions.json"
        if method in configs and configs[method] != config:
            raise ValueError(f"Cannot resume {method} with a different checkpoint")
        configs[method] = config
        write_json(config_path, {**base_config, "methods": list(configs.values())})
        if args.resume and method in summaries and saved_path.is_file():
            saved_rows = json.loads(saved_path.read_text(encoding="utf-8"))
            if [row["npz"] for row in saved_rows] != base_config["input_files"]:
                raise ValueError(f"Stored prediction order differs from the manifest for {method}")
            print(f"Retaining all {len(saved_rows)} completed {method} outputs.", flush=True)
            del model, saved_rows
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        rows = []
        for index, path in enumerate(files, start=1):
            pair = read_npz(path)
            row = {"method": method, **pair.metadata, "success": False}
            try:
                row.update(predict(pair, model, trainer, device, config["saved_args"]["n_points"]))
            except (ValueError, RuntimeError) as exc:
                row.update(status="inference_error", error=str(exc))
                print(f"{method}, {pair.metadata['npz']}: {exc}", flush=True)
            rows.append(row)
            if index % 100 == 0:
                print(f"{method}: {index}/{len(files)}", flush=True)
        summaries[method] = summarize(rows)
        write_json(saved_path, rows)
        write_json(summary_path, {"dataset_role": dataset_role, "methods": summaries})
        print(method, json.dumps(summaries[method]), flush=True)
        del model, rows
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    fields = ["method", "category", "sample_id", "pair_type", "npz", "status", "success", *THRESHOLDS,
              "translation_mm", "pose_rmse_mm", "inference_sec", "error"]
    flat_rows = []
    for method in summaries:
        for row in json.loads((output / f"{method}_predictions.json").read_text(encoding="utf-8")):
            flat_rows.append({field: row[field] for field in fields if field in row})
    write_csv(output / "per_pair_metrics.csv", flat_rows, fields)


if __name__ == "__main__":
    main()
