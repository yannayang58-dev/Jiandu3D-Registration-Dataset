"""Evaluate frozen Jiandu checkpoints on all 108 scanned fracture pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import numpy as np
from scipy.spatial import cKDTree


CHECKPOINTS = {
    "dcp": ("DCP-style", "dcp_best.pt"),
    "rpmnet": ("RPMNet-style", "rpmnet_best.pt"),
    "prnet": ("PRNet-style", "prnet_best.pt"),
    "rienet": ("RIENet-style", "rie_best.pt"),
    "prnet2048": ("PRNet-style (2048)", "prnet_2048_best.pt"),
}
EXPECTED_COUNT = 108
PACKED_POINTS = 2048
THRESHOLDS = {"rotation_deg": 5.0, "translation_normalized": 0.05, "pose_rmse_normalized": 0.05}
PLY_DTYPES = {
    "char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
    "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
    "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8",
}


@dataclass
class Pair:
    source: np.ndarray
    target: np.ndarray
    reference: np.ndarray
    recorded_reference: np.ndarray
    center: np.ndarray
    scale: float
    metadata: dict


def read_ply_xyz(path: Path) -> np.ndarray:
    """Read vertex coordinates from ASCII or binary PLY, ignoring other attributes."""
    with path.open("rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        encoding = None
        count = None
        element = None
        fields = []
        while line := handle.readline():
            parts = line.decode("ascii").split()
            if not parts:
                continue
            if parts[0] == "end_header":
                break
            if parts[0] == "format":
                encoding = parts[1]
            if parts[0] == "element":
                if element is None and parts[1] != "vertex":
                    raise ValueError(f"Expected the vertex element to appear first: {path}")
                element = parts[1]
                if element == "vertex":
                    count = int(parts[2])
            if parts[0] == "property" and element == "vertex":
                if len(parts) != 3:
                    raise ValueError(f"Unsupported list property in PLY vertices: {path}")
                fields.append((parts[2], PLY_DTYPES[parts[1]]))
        else:
            raise ValueError(f"Incomplete PLY header: {path}")
        if count is None or count < 1:
            raise ValueError(f"Empty vertex element: {path}")
        names = [name for name, _ in fields]
        if encoding == "ascii":
            points = np.loadtxt(handle, max_rows=count, usecols=[names.index(c) for c in "xyz"], ndmin=2)
        elif encoding in {"binary_little_endian", "binary_big_endian"}:
            endian = "<" if encoding == "binary_little_endian" else ">"
            vertices = np.fromfile(handle, dtype=np.dtype([(n, endian + t) for n, t in fields]), count=count)
            points = np.column_stack([vertices[c] for c in "xyz"])
        else:
            raise ValueError(f"Unsupported PLY encoding {encoding}: {path}")
    if len(points) != count or not np.isfinite(points).all():
        raise ValueError(f"Incomplete or nonfinite PLY vertices: {path}")
    return points


def apply_pose(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def fit_rmse(source: np.ndarray, target: np.ndarray, transform: np.ndarray) -> float:
    transformed = apply_pose(source, transform)
    forward, _ = cKDTree(target).query(transformed)
    reverse, _ = cKDTree(transformed).query(target)
    return float(np.sqrt(0.5 * (np.mean(forward ** 2) + np.mean(reverse ** 2))))


def sample(points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    indices = rng.choice(len(points), PACKED_POINTS, replace=len(points) < PACKED_POINTS)
    return np.asarray(points[indices], dtype=np.float32)


def read_reference(folder: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    canonical_json = folder / "GT" / "transform_A_to_B.json"
    if canonical_json.exists():
        path = canonical_json
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        direction = record.get("registration_direction", record.get("source_to_target"))
        if direction not in {"source_A_to_target_B", "A_to_B"}:
            raise ValueError(f"Unexpected reference direction {direction!r}: {path}")
        field = "T_source_to_target" if "T_source_to_target" in record else "matrix_4x4"
        recorded = np.asarray(record[field], dtype=np.float64)
        direction_basis = "explicit_json"
    elif folder.name == "8":
        path = folder / "GT" / "008GT.txt"
        recorded = np.loadtxt(path)
        field = "text_4x4"
        direction_basis = "release_A_to_B_convention_for_text_only_case"
    else:
        raise FileNotFoundError(f"Missing expected JSON reference: {canonical_json}")

    if recorded.shape != (4, 4) or not np.isfinite(recorded).all() or not np.allclose(recorded[3], [0, 0, 0, 1]):
        raise ValueError(f"Invalid homogeneous reference: {path}")
    transform = recorded.copy()
    rotation = transform[:3, :3]
    orthogonality_error = np.linalg.norm(rotation.T @ rotation - np.eye(3))
    if np.linalg.det(rotation) <= 0 or orthogonality_error > 0.01:
        raise ValueError(f"Reference rotation is not close to SO(3): {path}")
    projected = bool(direction_basis.startswith("release_") and orthogonality_error > 1e-5)
    if projected:
        # The only text reference was rounded to three decimal places.
        u, _, vt = np.linalg.svd(rotation)
        transform[:3, :3] = u @ vt
    metadata = {
        "reference_file": str(path),
        "reference_field": field,
        "reference_direction": "A_to_B",
        "reference_direction_basis": direction_basis,
        "reference_rotation_projected": projected,
        "reference_rotation_orthogonality_error": float(orthogonality_error),
    }
    return transform, recorded, metadata


def sample_fracture_pair(folder: Path, rng: np.random.Generator):
    source_path = folder / "fracture_faces" / "fracture_A.ply"
    if not source_path.exists() and folder.name == "53":
        source_path = folder / "fracture_faces" / "frature_A.ply"
    target_path = folder / "fracture_faces" / "fracture_B.ply"
    source_raw, target_raw = read_ply_xyz(source_path), read_ply_xyz(target_path)
    source_packed, target_packed = sample(source_raw, rng), sample(target_raw, rng)
    metadata = {
        "pair_id": int(folder.name),
        "source_ply": str(source_path),
        "target_ply": str(target_path),
        "source_point_count": len(source_raw),
        "target_point_count": len(target_raw),
    }
    return source_packed, target_packed, metadata


def normalize_pair_points(source: np.ndarray, target: np.ndarray):
    combined = np.concatenate([source, target])
    center = combined.mean(axis=0)
    scale = float(max(np.linalg.norm(combined - center, axis=1).max(), 1e-8))
    return (source - center) / scale, (target - center) / scale, center, scale


def prepare_pair(folder: Path, rng: np.random.Generator) -> Pair:
    source_packed, target_packed, metadata = sample_fracture_pair(folder, rng)
    source, target, center, scale = normalize_pair_points(source_packed, target_packed)
    reference_mm, recorded, reference_metadata = read_reference(folder)
    metadata = {**reference_metadata, **metadata}
    reference = reference_mm.copy()
    reference[:3, 3] = (reference_mm[:3, :3] @ center + reference_mm[:3, 3] - center) / scale
    metadata.update({
        "normalization_center": center.tolist(),
        "normalization_scale": scale,
        "reference_forward_face_nn_rmse_mm": fit_rmse(source_packed, target_packed, reference_mm),
        "reference_reverse_face_nn_rmse_mm": fit_rmse(source_packed, target_packed, np.linalg.inv(reference_mm)),
    })
    return Pair(source, target, reference, recorded, center, scale, metadata)


def read_trainer(path: Path):
    spec = importlib.util.spec_from_file_location("archived_jiandu_trainer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import archived trainer: {path}")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def load_checkpoint(method: str, root: Path, trainer, device: torch.device):
    label, filename = CHECKPOINTS[method]
    path = root / filename
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["args"]
    model = trainer.build_model(saved["model"], saved["emb_dim"], saved["heads"], saved["n_blocks"],
                                saved["prnet_iters"], saved["sinkhorn_iters"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device).eval()
    config = {
        "method": method, "label": label, "checkpoint": str(path),
        "checkpoint_sha256": sha256(path), "epoch": checkpoint["epoch"], "saved_args": saved,
    }
    return model, config


def model_sample(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points
    indices = np.arange(count) % len(points) if len(points) < count else np.linspace(0, len(points) - 1, count).astype(np.int64)
    return points[indices]


def to_mm(pose: np.ndarray, pair: Pair) -> np.ndarray:
    converted = pose.copy()
    converted[:3, 3] = pair.scale * pose[:3, 3] - pose[:3, :3] @ pair.center + pair.center
    return converted


def predict(pair: Pair, model, trainer, device: torch.device, n_points: int) -> dict:
    source = torch.from_numpy(model_sample(pair.source, n_points))[None].to(device)
    target = torch.from_numpy(model_sample(pair.target, n_points))[None].to(device)
    reference = torch.as_tensor(pair.reference, dtype=torch.float32, device=device)[None]
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model(source, target)
        rotation, translation = output["R"], output["t"]
        if not torch.isfinite(rotation).all() or not torch.isfinite(translation).all():
            raise ValueError("Model returned a nonfinite pose")
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        rotation_error = trainer.rotation_geodesic_error_deg(rotation, reference[:, :3, :3]).item()
        translation_error = (translation - reference[:, :3, 3]).norm(dim=1).item()
        pose_rmse = trainer.rmse_to_gt_pose(source, rotation, translation, reference[:, :3, :3], reference[:, :3, 3]).item()
    metrics = {
        "rotation_deg": rotation_error,
        "translation_normalized": translation_error,
        "pose_rmse_normalized": pose_rmse,
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Model metrics were nonfinite")
    success = all(metrics[key] <= limit for key, limit in THRESHOLDS.items())
    predicted = np.eye(4)
    predicted[:3, :3] = rotation[0].cpu().numpy()
    predicted[:3, 3] = translation[0].cpu().numpy()
    predicted_mm = to_mm(predicted, pair)
    reference_mm = to_mm(pair.reference, pair)
    return {
        **metrics,
        "translation_mm": float(np.linalg.norm(predicted_mm[:3, 3] - reference_mm[:3, 3])),
        "pose_rmse_mm": float(pose_rmse * pair.scale),
        "inference_sec": elapsed,
        "status": "ok",
        "success": success,
        "prediction_normalized": predicted.tolist(), "prediction_mm": predicted_mm.tolist(),
        "reference_normalized": pair.reference.tolist(), "reference_mm": reference_mm.tolist(),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(rows: list[dict]) -> dict:
    valid = [row for row in rows if row["status"] == "ok"]
    success_count = sum(row["success"] for row in rows)
    keys = [*THRESHOLDS, "translation_mm", "pose_rmse_mm", "inference_sec"]
    return {
        "total": len(rows), "valid_predictions": len(valid), "failed_inputs_or_inference": len(rows) - len(valid),
        "registration_successes": success_count, "registration_failures": len(rows) - success_count,
        "recall_percent": 100.0 * success_count / len(rows),
        "mean": {key: float(np.mean([row[key] for row in valid])) if valid else None for key in keys},
        "median": {key: float(np.median([row[key] for row in valid])) if valid else None for key in keys},
    }


def write_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def draw_case(root: Path, row: dict, label: str, status: str, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = root / str(row["pair_id"])
    source = read_ply_xyz(folder / "fragments" / "fragment_A.ply")
    target = read_ply_xyz(folder / "fragments" / "fragment_B.ply")
    rng = np.random.default_rng(row["pair_id"])
    source = source[rng.choice(len(source), min(len(source), 4500), replace=False)]
    target = target[rng.choice(len(target), min(len(target), 4500), replace=False)]
    reference = apply_pose(source, np.array(row["reference_mm"]))
    predicted = apply_pose(source, np.array(row["prediction_mm"]))
    combined = np.vstack((reference, target))
    origin = combined.mean(axis=0)
    _, _, vh = np.linalg.svd(combined - origin, full_matrices=False)
    planes = [(cloud - origin) @ vh[:2].T for cloud in (source, predicted, reference, target)]
    views = ("Initial raw scan poses", "Predicted alignment", "Reference alignment")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), constrained_layout=True)
    for ax, cloud, view in zip(axes, planes[:3], views):
        ax.scatter(*planes[-1].T, s=1.1, color="#267f86", alpha=0.48, linewidths=0, label="Target B")
        ax.scatter(*cloud.T, s=1.1, color="#bb542b", alpha=0.48, linewidths=0, label="Source A")
        ax.set(title=view, xlabel="Reference PCA axis 1 (mm)")
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Reference PCA axis 2 (mm)")
    axes[-1].legend(loc="best", frameon=False, markerscale=4)
    fig.suptitle(f"Scanned pair {row['pair_id']} · {label} · {status}\n"
                 f"RE {row['rotation_deg']:.2f}°  |  TE {row['translation_normalized']:.4f}  |  Pose RMSE {row['pose_rmse_normalized']:.4f}")
    fig.savefig(output, dpi=220)
    plt.close(fig)


def visualize_cases(root: Path, output: Path, rows: dict[str, list[dict]]) -> None:
    selected = []
    for method, model_rows in rows.items():
        valid = [row for row in model_rows if row["status"] == "ok"]
        for succeeded, status in ((True, "success"), (False, "failure")):
            group = sorted((row for row in valid if row["success"] == succeeded), key=lambda row: row["pose_rmse_normalized"])
            if not group:
                continue
            selected_row = group[len(group) // 2]
            filename = f"{method}_{status}_{selected_row['pair_id']:03d}.png"
            draw_case(root, selected_row, CHECKPOINTS[method][0], status, output / filename)
            selected.append({"method": method, "status": status, "pair_id": selected_row["pair_id"], "filename": filename})
    write_json(output / "selected_cases.json", selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=CHECKPOINTS, default=["prnet2048", "dcp"])
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    data_root, checkpoint_root = args.data_root.resolve(), args.checkpoint_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ids = sorted(int(path.name) for path in data_root.iterdir() if path.is_dir() and path.name.isdecimal())
    if ids != list(range(EXPECTED_COUNT)):
        raise ValueError(f"Expected numeric pair directories 0–107. Found: {ids}")
    trainer_path = Path(__file__).resolve().parent / "archived_code" / "train_Jiandu_deep_pose.py"
    trainer = read_trainer(trainer_path)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    pairs, input_rows = {}, []
    for pair_id in ids:
        try:
            pair = prepare_pair(data_root / str(pair_id), rng)
            pairs[pair_id] = pair
            input_rows.append({"status": "ok", **pair.metadata, "recorded_reference_mm": pair.recorded_reference.tolist()})
        except (ValueError, OSError, KeyError) as exc:
            input_rows.append({"pair_id": pair_id, "status": "input_error", "error": str(exc)})
            print(f"Pair {pair_id} input error: {exc}", flush=True)
    write_json(output / "input_audit.json", input_rows)
    print(f"Loaded {len(pairs)}/{len(ids)} input pairs on {device}.", flush=True)

    all_rows, all_summaries, configs = {}, {}, []
    for method in args.models:
        model, config = load_checkpoint(method, checkpoint_root, trainer, device)
        configs.append(config)
        print(f"Evaluating {config['label']} (checkpoint epoch {config['epoch']}).", flush=True)
        model_rows = []
        for i, pair_id in enumerate(ids, start=1):
            row = {"method": method, "pair_id": pair_id, "success": False}
            if pair_id not in pairs:
                row.update(status="input_error", error=input_rows[pair_id]["error"])
            else:
                try:
                    row.update(predict(pairs[pair_id], model, trainer, device, config["saved_args"]["n_points"]))
                except (ValueError, RuntimeError) as exc:
                    row.update(status="inference_error", error=str(exc))
                    print(f"{method}, pair {pair_id}: {exc}", flush=True)
            model_rows.append(row)
            if i % 12 == 0:
                print(f"{method}: {i}/{len(ids)}", flush=True)
        all_rows[method] = model_rows
        all_summaries[method] = summarize(model_rows)
        write_json(output / f"{method}_predictions.json", model_rows)
        write_json(output / "summary.json", all_summaries)
        print(json.dumps(all_summaries[method]), flush=True)
        del model
    flat_rows = [row for model_rows in all_rows.values() for row in model_rows]
    write_csv(output / "per_pair_metrics.csv", flat_rows,
              ["method", "pair_id", "status", "success", *THRESHOLDS, "translation_mm", "pose_rmse_mm", "inference_sec", "error"])
    write_json(output / "run_config.json", {
        "data_root": str(data_root), "trainer": str(trainer_path), "trainer_sha256": sha256(trainer_path),
        "seed": args.seed, "device": str(device), "torch_version": torch.__version__,
        "packed_points_per_side": PACKED_POINTS, "input_status_counts": dict(Counter(row["status"] for row in input_rows)),
        "thresholds_inclusive": THRESHOLDS, "normalization": "shared centroid and maximum radius of both 2048-point samples",
        "methods": configs,
    })
    visualize_cases(data_root, output, all_rows)


if __name__ == "__main__":
    main()
