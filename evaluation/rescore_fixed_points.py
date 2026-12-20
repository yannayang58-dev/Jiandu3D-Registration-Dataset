"""Rescore archived registration poses on the 2,048 packed source points."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np


POINT_COUNT = 2048
THRESHOLDS = (5.0, 0.05, 0.05)
TRADITIONAL = ("icp", "gicp", "fpfh_ransac", "fgr")
LEARNED = ("dcp", "rpmnet", "rienet", "prnet", "prnet2048")
REFINED = ("dcp", "prnet", "rpmnet", "rienet")


@dataclass
class Pair:
    source: np.ndarray
    reference: np.ndarray
    center: np.ndarray
    scale: float
    pair_type: str


@dataclass
class Saved:
    pose: np.ndarray | None
    rotation: float
    translation: float
    rmse: float
    success: bool


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def archive_key(path):
    return PurePosixPath(*PurePosixPath(str(path).replace("\\", "/")).parts[-4:]).as_posix()


def indexed(rows, get_key):
    result = {get_key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate case identifiers in the input")
    return result


def require_case_keys(expected, actual, description):
    if expected.keys() != actual.keys():
        missing = sorted(expected.keys() - actual.keys())[:5]
        extra = sorted(actual.keys() - expected.keys())[:5]
        raise ValueError(f"{description}: missing {missing}; unexpected {extra}")


def homogeneous(values):
    result = np.asarray(values, dtype=np.float64)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
        or not np.allclose(result[3], (0, 0, 0, 1))):
        raise ValueError("Expected a finite homogeneous 4-by-4 transform")
    return result


def normalized_pose(mm_pose, center, scale):
    matrix = homogeneous(mm_pose).copy()
    rotation, translation = matrix[:3, :3], matrix[:3, 3]
    matrix[:3, 3] = (rotation @ center + translation - center) / scale
    return matrix


def read_pair(file):
    with np.load(file, allow_pickle=False) as data:
        source = data["source"].astype(np.float64)
        target = data["target"]
        reference = homogeneous(data["transform_gt"])
        center = data["norm_center"].astype(np.float64)
        scale = float(data["norm_scale"].item())
        pair_type = data["pair_type"].item()
        if (source.shape != (POINT_COUNT, 3) or target.shape != source.shape
            or not np.isfinite(source).all() or not np.isfinite(target).all()
            or center.shape != (3,) or not np.isfinite(center).all()
            or not np.isfinite(scale) or scale <= 0 or data["normalized"].item() != 1
            or data["split"].item() != "test" or data["mode"].item() != "fracture"):
            raise ValueError("Expected a normalized packed fracture-surface test pair")
        if not (np.array_equal(reference[:3, :3], data["R_gt"])
                and np.array_equal(reference[:3, 3], data["t_gt"])):
            raise ValueError("The decomposed pose disagrees with transform_gt")
        if "transform_gt_mm" in data:
            normalized = normalized_pose(data["transform_gt_mm"], center, scale)
            if not np.allclose(reference, normalized, atol=8e-7, rtol=0):
                raise ValueError("Synthetic transforms disagree after normalization")
            if pair_type != f"{data['source_tag'].item()}_to_A" or pair_type not in {"B_to_A", "M_to_A"}:
                raise ValueError("Synthetic source metadata disagree with the pair direction")
    return Pair(source, reference, center, scale, pair_type)


def read_pairs(input_path, expected_size):
    if input_path.is_dir():
        manifest = read_json(input_path / "test_manifest.json")
        pairs = {}
        for entry in manifest:
            key = archive_key(entry["relative_npz"])
            if key in pairs:
                raise ValueError(f"Duplicate test case {key}")
            pairs[key] = read_pair(input_path.parent / key)
    else:
        manifest = None
        pairs = {}
        with tarfile.open(input_path, "r|*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                path = PurePosixPath(member.name)
                if path.parts[-2:] == ("fracture", "test_manifest.json"):
                    with archive.extractfile(member) as stream:
                        manifest = json.loads(stream.read().decode("utf-8-sig"))
                elif path.parts[-4:-2] == ("fracture", "test") and path.suffix == ".npz":
                    key = archive_key(path)
                    if key in pairs:
                        raise ValueError(f"Duplicate packed test case {key}")
                    with archive.extractfile(member) as stream:
                        pairs[key] = read_pair(io.BytesIO(stream.read()))
                if manifest is not None and len(pairs) == expected_size:
                    break
    if manifest is None or len(manifest) != expected_size:
        raise ValueError(f"Expected a test manifest with {expected_size} pairs")
    entries = indexed(manifest, lambda row: archive_key(row["relative_npz"]))
    require_case_keys(entries, pairs, "packed pairs")
    for key, entry in entries.items():
        if pairs[key].pair_type != entry["pair_type"]:
            raise ValueError(f"Manifest direction does not match the packed pair {key}")
    return {key: pairs[key] for key in entries}


def pose_metrics(source, predicted, reference):
    """Score source-to-target transforms in normalized coordinates."""
    r_p, r_g = predicted[:3, :3], reference[:3, :3]
    delta = predicted[:3, 3] - reference[:3, 3]
    trace = np.trace(r_p.T @ r_g)
    rotation = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    residual = source @ (r_p - r_g).T + delta
    return float(rotation), float(np.linalg.norm(delta)), float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def reference_check(actual, expected, case):
    if not np.allclose(actual, expected, atol=1e-12, rtol=0):
        raise ValueError(f"Prediction reference and packed reference disagree for {case}")


def read_learned(path, pairs, *, scanned=False):
    if scanned:
        rows = indexed(read_json(path), lambda row: f"fracture/test/scanned/scanned_{row['pair_id']:03}.npz")
    else:
        rows = indexed(read_json(path), lambda row: archive_key(row["npz"]))
    require_case_keys(pairs, rows, str(path))
    result = {}
    for key, pair in pairs.items():
        row = rows[key]
        if scanned:
            matrix = normalized_pose(row["prediction_mm"], pair.center, pair.scale)
            saved_ref = normalized_pose(row["reference_mm"], pair.center, pair.scale)
        else:
            if row["pair_type"] != pair.pair_type or row["status"] != "ok":
                raise ValueError(f"Unexpected synthetic learned result for {key}")
            matrix = homogeneous(row["prediction_normalized"])
            saved_ref = homogeneous(row["reference_normalized"])
        reference_check(saved_ref, pair.reference, key)
        result[key] = Saved(matrix, row["rotation_deg"], row["translation_normalized"],
                            row["pose_rmse_normalized"], row["success"])
    return result


def read_traditional(path, pairs):
    rows = indexed(read_csv(path), lambda row: archive_key(row["npz"]))
    require_case_keys(pairs, rows, str(path))
    result = {}
    for key, row in rows.items():
        if row["pair_type"] != pairs[key].pair_type:
            raise ValueError(f"Traditional result direction disagrees for {key}")
        saved = (float(row["R_error"]), float(row["t_error"]), float(row["rmse"]), bool(float(row["success"])))
        matrix = homogeneous(json.loads(row["T_pred"])) if row["ok"] == "True" else None
        result[key] = Saved(matrix, *saved)
    return result


def read_refined(root, method, pairs, initial):
    poses = indexed(read_json(root / f"{method}_refined.json"), lambda row: archive_key(row["npz"]))
    metrics = indexed(read_csv(root / f"{method}_per_pair.csv"), lambda row: archive_key(row["npz"]))
    require_case_keys(pairs, poses, f"{method} refined poses")
    require_case_keys(pairs, metrics, f"{method} refined scores")
    result = {}
    for key, pair in pairs.items():
        row = metrics[key]
        if row["pair_type"] != pair.pair_type or (row["before_success"] == "True") != initial[key].success:
            raise ValueError(f"The archived refinement input disagrees for {key}")
        result[key] = Saved(homogeneous(poses[key]["refined_normalized"]),
                            float(row["after_rotation_deg"]), float(row["after_translation_normalized"]),
                            float(row["after_pose_rmse_normalized"]), row["after_success"] == "True")
    return result


def rescore(method, pairs, archived, old_points, learned):
    indices = np.linspace(0, POINT_COUNT - 1, old_points).astype(np.int64)
    rows = []
    for key, pair in pairs.items():
        saved = archived[key]
        row = {"method": method, "case_key": key, "pair_type": pair.pair_type,
               "returned": saved.pose is not None, "archived_rotation_deg": saved.rotation,
               "archived_translation_normalized": saved.translation, "archived_pose_rmse": saved.rmse,
               "archived_success": saved.success}
        if saved.pose is None:
            if saved.success:
                raise ValueError(f"Missing pose was scored as a success: {method} / {key}")
            rows.append({**row, "rotation_deg": float("nan"), "translation_normalized": float("nan"),
                         "pose_rmse_2048": float("nan"), "success_2048": False})
            continue

        rotation, translation, rmse = pose_metrics(pair.source, saved.pose, pair.reference)
        _, _, previous_rmse = pose_metrics(pair.source[indices], saved.pose, pair.reference)
        if (abs(rotation - saved.rotation) > (0.09 if learned else 1e-5)
            or not np.allclose((translation, previous_rmse), (saved.translation, saved.rmse), atol=2e-6, rtol=2e-6)
            or saved.success != all(value <= limit for value, limit in zip(
                (saved.rotation, saved.translation, saved.rmse), THRESHOLDS))):
            raise ValueError(f"Stored metrics cannot be reproduced for {method} / {key}")
        success = all(value <= limit for value, limit in zip((rotation, translation, rmse), THRESHOLDS))
        rows.append({**row, "rotation_deg": rotation, "translation_normalized": translation,
                     "pose_rmse_2048": rmse, "success_2048": success})
    return rows


def summarize(rows):
    finite = [row for row in rows if row["returned"]]
    old = sum(row["archived_success"] for row in rows)
    new = sum(row["success_2048"] for row in rows)
    return {"method": rows[0]["method"], "attempted": len(rows), "finite_returned": len(finite),
            "archived_mean_rotation_deg": np.mean([row["archived_rotation_deg"] for row in finite]),
            "mean_rotation_deg": np.mean([row["rotation_deg"] for row in finite]),
            "archived_mean_translation_normalized": np.mean([row["archived_translation_normalized"] for row in finite]),
            "mean_translation_normalized": np.mean([row["translation_normalized"] for row in finite]),
            "archived_mean_pose_rmse": np.mean([row["archived_pose_rmse"] for row in finite]),
            "mean_pose_rmse_2048": np.mean([row["pose_rmse_2048"] for row in finite]),
            "archived_successes": old, "successes_2048": new,
            "archived_recall_percent": 100 * old / len(rows), "recall_percent_2048": 100 * new / len(rows),
            "gains": sum(not row["archived_success"] and row["success_2048"] for row in rows),
            "losses": sum(row["archived_success"] and not row["success_2048"] for row in rows)}


def standard_score(benchmark, pairs, *, scanned):
    learned_root = benchmark / ("archived_protocol_108/learned" if scanned else "full_published_synthetic")
    traditional_root = benchmark / ("archived_protocol_108/traditional" if scanned else "synthetic_traditional")
    learned_poses = {method: read_learned(learned_root / f"{method}_predictions.json", pairs, scanned=scanned)
                     for method in LEARNED}
    result = {method: rescore(method, pairs, read_traditional(traditional_root / method /
              f"test_{method}_details.csv", pairs), POINT_COUNT, learned=False) for method in TRADITIONAL}
    result.update({method: rescore(method, pairs, poses, POINT_COUNT if method == "prnet2048" else 1024, learned=True)
                   for method, poses in learned_poses.items()})
    return result, learned_poses


def compare_refinements(benchmark, pairs, before_rows, before_poses):
    root = benchmark / "synthetic_icp"
    summaries = []
    details = []
    for method in REFINED:
        after_poses = read_refined(root, method, pairs, before_poses[method])
        after = rescore(method, pairs, after_poses, 1024, learned=False)
        before = before_rows[method]
        initial, refined = summarize(before), summarize(after)
        transitions = []
        for row_b, row_a in zip(before, after, strict=True):
            assert row_b["case_key"] == row_a["case_key"]
            transitions.append((row_b["success_2048"], row_a["success_2048"]))
            names = ("rotation_deg", "translation_normalized", "archived_pose_rmse", "pose_rmse_2048", "success_2048")
            details.append({"method": method, "case_key": row_b["case_key"], "pair_type": row_b["pair_type"],
                            **{f"before_{k}": row_b[k] for k in names}, **{f"after_{k}": row_a[k] for k in names}})
        old_summary = read_json(root / f"{method}_summary.json")
        summaries.append({"method": method, "attempted": len(pairs),
                          "archived_before_successes": initial["archived_successes"],
                          "archived_after_successes": refined["archived_successes"],
                          "before_successes_2048": initial["successes_2048"],
                          "after_successes_2048": refined["successes_2048"],
                          "before_recall_percent_2048": initial["recall_percent_2048"],
                          "after_recall_percent_2048": refined["recall_percent_2048"],
                          "before_mean_pose_rmse_2048": initial["mean_pose_rmse_2048"],
                          "after_mean_pose_rmse_2048": refined["mean_pose_rmse_2048"],
                          "successful_to_unsuccessful_2048": transitions.count((True, False)),
                          "unsuccessful_to_successful_2048": transitions.count((False, True)),
                          "no_correspondence": old_summary["no_correspondence"]})
    return summaries, details


def audit_scanned_references(root, pairs):
    for key, pair in pairs.items():
        if pair.pair_type != "A_to_B":
            raise ValueError(f"Expected stored scan direction A_to_B for {key}")
        pair_id = int(PurePosixPath(key).stem.split("_")[-1])
        path = root / str(pair_id) / "GT"
        if pair_id == 8:
            matrix = homogeneous(np.loadtxt(path / "008GT.txt"))
            u, _, vt = np.linalg.svd(matrix[:3, :3])
            matrix[:3, :3] = u @ vt
        else:
            row = read_json(path / "transform_A_to_B.json")
            if row.get("registration_direction", row.get("source_to_target")) not in {"source_A_to_target_B", "A_to_B"}:
                raise ValueError(f"Unexpected released reference direction in {path}")
            matrix = row.get("T_source_to_target", row.get("matrix_4x4"))
        packed = normalized_pose(matrix, pair.center, pair.scale).astype(np.float32)
        if not np.allclose(packed, pair.reference, atol=4e-7, rtol=0):
            raise ValueError(f"Packed scan reference differs from the release for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-input", type=Path, required=True, help="Official tar archive or extracted fracture directory")
    parser.add_argument("--scanned-input", type=Path, required=True, help="Packed scanned fracture directory")
    parser.add_argument("--scanned-references", type=Path, help="Optional released scan root with GT sidecars")
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    synthetic = read_pairs(args.synthetic_input, 1835)
    scanned = read_pairs(args.scanned_input, 108)
    if args.scanned_references:
        audit_scanned_references(args.scanned_references, scanned)
    table3, poses3 = standard_score(args.benchmark, synthetic, scanned=False)
    table4, refinement = compare_refinements(args.benchmark, synthetic, table3, poses3)
    table6, _ = standard_score(args.benchmark, scanned, scanned=True)
    table5 = read_csv(args.benchmark / "selected_synthetic_results.csv")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("table3", table3), ("table6", table6)):
        write_csv(args.output / f"{name}_summary.csv", [summarize(values) for values in rows.values()])
        write_csv(args.output / f"{name}_per_pair.csv", [row for group in rows.values() for row in group])
    write_csv(args.output / "table4_summary.csv", table4)
    write_csv(args.output / "table4_per_pair.csv", refinement)
    with (args.output / "protocol.json").open("w", encoding="utf-8") as stream:
        json.dump({"points_for_pose_rmse": POINT_COUNT, "synthetic_pairs": len(synthetic), "scanned_pairs": len(scanned),
                   "release_scan_references_checked": args.scanned_references is not None,
                   "thresholds_inclusive": dict(zip(("rotation_deg", "translation_normalized", "pose_rmse"), THRESHOLDS)),
                   "rotation": "Geodesic angle in degrees from trace with cosine clipped to [-1,1] for every method",
                   "translation": "Euclidean distance between translations in the packed normalized frame",
                   "archived_scores": "Retained in the error and recall comparisons for verification",
                   "recall_denominator": "All attempted pairs. Failed returns remain failures.",
                   "table5": {"cases": len({row["case"] for row in table5}), "rows": len(table5),
                              "scope": "Existing case study already scores all 2048 packed source points",
                              "archived_csv_sha256": hashlib.sha256((args.benchmark /
                                  "selected_synthetic_results.csv").read_bytes()).hexdigest()}}, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
