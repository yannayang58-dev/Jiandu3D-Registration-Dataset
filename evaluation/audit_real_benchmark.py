"""Verify every scanned registration directly from the archived point clouds and poses."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_scanned import read_ply_xyz


PAIR_IDS = range(108)
PACKED_POINTS = 2048
METHOD_INPUT_COUNTS = {
    "prnet2048": 2048, "dcp": 1024, "rpmnet": 1024, "prnet": 1024, "rienet": 1024,
    "fgr_icp": 2048, "fpfh_ransac_icp": 2048,
}
METRICS = ("rotation_deg", "translation_normalized", "pose_rmse_normalized")
LIMITS = (5.0, 0.05, 0.05)


def read_input(root, pair_id, rng):
    case = root / str(pair_id)
    source_name = "frature_A.ply" if pair_id == 53 else "fracture_A.ply"
    clouds = []
    for name in (source_name, "fracture_B.ply"):
        xyz = read_ply_xyz(case / "fracture_faces" / name)
        indices = rng.choice(len(xyz), PACKED_POINTS, replace=len(xyz) < PACKED_POINTS)
        clouds.append(xyz[indices].astype(np.float32))
    all_points = np.vstack(clouds)
    center = all_points.mean(axis=0)
    scale = float(np.max(np.linalg.norm(all_points - center, axis=1)))
    assert np.isfinite(scale) and scale > 0, pair_id

    reference_path = case / "GT" / "transform_A_to_B.json"
    if pair_id == 8 and not reference_path.is_file():
        reference_file = case / "GT" / "008GT.txt"
        reference = np.loadtxt(reference_file)
        u, _, vt = np.linalg.svd(reference[:3, :3])
        reference[:3, :3] = u @ vt
    else:
        obj = json.loads(reference_path.read_text(encoding="utf-8-sig"))
        assert obj.get("registration_direction", obj.get("source_to_target")) in {
            "source_A_to_target_B", "A_to_B",
        }, pair_id
        reference = np.asarray(obj.get("T_source_to_target", obj.get("matrix_4x4")), dtype=np.float64)
    reference[:3, 3] = (reference[:3, :3] @ center + reference[:3, 3] - center) / scale
    return (clouds[0] - center) / scale, reference, scale


def score(source, predicted, reference):
    pr, pt = predicted[:3, :3], predicted[:3, 3]
    rr, rt = reference[:3, :3], reference[:3, 3]
    cos = (np.trace(pr @ rr.T) - 1.0) / 2.0
    rotation = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    translation = np.linalg.norm(pt - rt)
    differences = source @ (pr - rr).T + (pt - rt)
    rmse = np.sqrt(np.mean(np.einsum("ij,ij->i", differences, differences)))
    return np.array([rotation, translation, rmse])


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20260602, type=int)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    pairs = {pair_id: read_input(args.data_root, pair_id, rng) for pair_id in PAIR_IDS}
    grouped = defaultdict(list)
    detail = []
    for method, count in METHOD_INPUT_COUNTS.items():
        rows = json.loads((args.predictions / f"{method}_predictions.json").read_text(encoding="utf-8"))
        assert sorted(row["pair_id"] for row in rows) == list(PAIR_IDS), method
        indices = np.linspace(0, PACKED_POINTS - 1, count).astype(np.int64)
        for row in rows:
            pair_id = row["pair_id"]
            packed, reference, scale = pairs[pair_id]
            assert np.allclose(reference, row["reference_normalized"], rtol=1e-7, atol=1e-7), (method, pair_id)
            prediction = np.array(row["prediction_normalized"], dtype=np.float64)
            vec = score(packed[indices].astype(np.float64), prediction, reference)
            assert np.isfinite(vec).all(), (method, pair_id)
            succeeds = np.all(vec <= LIMITS)
            assert succeeds == row["success"], (method, pair_id, vec)
            grouped[method].append(vec)
            detail.append({
                "method": method, "pair_id": pair_id, **dict(zip(METRICS, vec)),
                "pose_rmse_mm": vec[2] * scale, "success": bool(succeeds),
            })

    summary, total = [], len(PAIR_IDS)
    for method, values in grouped.items():
        errors = np.asarray(values)
        passed = errors <= LIMITS
        successes = int(passed.all(axis=1).sum())
        summary.append({
            "method": method, "test_pairs": total, "successes": successes,
            "recall_percent": successes * 100.0 / total,
            **{f"mean_{name}": value for name, value in zip(METRICS, errors.mean(axis=0))},
            "pass_rotation_only": int(passed[:, 0].sum()),
            "pass_translation_only": int(passed[:, 1].sum()),
            "pass_rmse_only": int(passed[:, 2].sum()),
            "pass_rotation_and_translation": int(passed[:, :2].all(axis=1).sum()),
        })
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "independent_summary.csv", summary)
    save_csv(args.output / "independent_per_pair.csv", detail)
    for item in summary:
        print(item)


if __name__ == "__main__":
    main()
