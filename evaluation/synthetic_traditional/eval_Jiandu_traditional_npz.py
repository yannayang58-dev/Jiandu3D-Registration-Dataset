#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Traditional point-cloud registration baselines for Jiandu fracture-face dataset.

Input dataset format:
    Jiandu_ModelNetStyle/fracture
        train_manifest.json
        val_manifest.json
        test_manifest.json
        train/...
        val/...
        test/...

Each .npz is expected to contain:
    source, target, transform_gt

Methods:
    icp                 identity-init point-to-point ICP
    gicp                identity-init Generalized ICP
    fpfh_ransac         FPFH + RANSAC global registration
    fgr                 FPFH + Fast Global Registration
    fpfh_ransac_icp     FPFH + RANSAC + ICP refinement
    fgr_icp             FGR + ICP refinement

Metrics:
    R_error_deg, t_error, rmse_pose, recall

Recall success rule by default:
    R_error_deg <= 5 and t_error <= 0.05 and rmse_pose <= 0.05

Note:
    This script evaluates in the same normalized coordinate system as the deep models.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import open3d as o3d
from tqdm import tqdm


# -----------------------------
# Data loading
# -----------------------------

def load_manifest(data_root: Path, split: str) -> List[Dict]:
    manifest_path = data_root / f"{split}_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    fixed = []
    for rec in records:
        npz_path = None

        # Preferred: absolute npz path written by modelnet40_style.py
        if isinstance(rec, dict) and rec.get("npz"):
            p = Path(rec["npz"])
            if p.exists():
                npz_path = p

        # Fallback: relative path from Jiandu_ModelNetStyle root
        if npz_path is None and isinstance(rec, dict) and rec.get("relative_npz"):
            rel = Path(rec["relative_npz"])
            # data_root = .../Jiandu_ModelNetStyle/fracture
            p = data_root.parent / rel
            if p.exists():
                npz_path = p

        if npz_path is None:
            raise FileNotFoundError(f"Cannot resolve npz path from record: {rec}")

        rec2 = dict(rec)
        rec2["resolved_npz"] = str(npz_path)
        fixed.append(rec2)

    return fixed


def load_npz_pair(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    data = np.load(npz_path, allow_pickle=True)
    source = data["source"].astype(np.float64)
    target = data["target"].astype(np.float64)
    T_gt = data["transform_gt"].astype(np.float64)

    meta = {}
    for key in ["category", "split", "sample_id", "pair_type", "source_tag"]:
        if key in data:
            v = data[key]
            try:
                v = v.item()
            except Exception:
                v = str(v)
            meta[key] = str(v)

    return source, target, T_gt, meta


# -----------------------------
# Geometry helpers
# -----------------------------

def make_pcd(points: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return pcd


def estimate_normals(pcd: o3d.geometry.PointCloud, radius: float, max_nn: int = 30) -> None:
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=float(radius), max_nn=int(max_nn))
    )
    try:
        pcd.normalize_normals()
    except Exception:
        pass


def preprocess_fpfh(
    points: np.ndarray,
    voxel_size: float,
    normal_radius_factor: float = 2.0,
    fpfh_radius_factor: float = 5.0,
) -> Tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    pcd = make_pcd(points)
    if voxel_size > 0:
        pcd_down = pcd.voxel_down_sample(float(voxel_size))
    else:
        pcd_down = pcd

    if len(pcd_down.points) < 10:
        pcd_down = pcd

    normal_radius = max(float(voxel_size) * normal_radius_factor, 1e-4)
    fpfh_radius = max(float(voxel_size) * fpfh_radius_factor, 1e-4)

    estimate_normals(pcd_down, radius=normal_radius, max_nn=30)
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=fpfh_radius, max_nn=100),
    )
    return pcd_down, fpfh


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    return points @ R.T + t[None, :]


def compose_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# -----------------------------
# Metrics
# -----------------------------

def rotation_error_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    R_rel = R_pred.T @ R_gt
    cos_theta = (np.trace(R_rel) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def compute_metrics(
    source: np.ndarray,
    T_pred: np.ndarray,
    T_gt: np.ndarray,
    r_thresh: float,
    t_thresh: float,
    rmse_thresh: float,
) -> Dict[str, float]:
    R_pred = T_pred[:3, :3]
    t_pred = T_pred[:3, 3]
    R_gt = T_gt[:3, :3]
    t_gt = T_gt[:3, 3]

    r_err = rotation_error_deg(R_pred, R_gt)
    t_err = float(np.linalg.norm(t_pred - t_gt))

    pred_pts = transform_points(source, T_pred)
    gt_pts = transform_points(source, T_gt)
    rmse = float(np.sqrt(np.mean(np.sum((pred_pts - gt_pts) ** 2, axis=1))))

    success = float((r_err <= r_thresh) and (t_err <= t_thresh) and (rmse <= rmse_thresh))

    return {
        "R_error": r_err,
        "t_error": t_err,
        "rmse": rmse,
        "success": success,
    }


# -----------------------------
# Registration methods
# -----------------------------

def run_icp(
    source: np.ndarray,
    target: np.ndarray,
    init_T: Optional[np.ndarray],
    max_corr: float,
    icp_iters: int,
    point_to_plane: bool = False,
) -> np.ndarray:
    src = make_pcd(source)
    tgt = make_pcd(target)

    if point_to_plane:
        estimate_normals(tgt, radius=max_corr * 2.0, max_nn=30)
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()

    if init_T is None:
        init_T = np.eye(4, dtype=np.float64)

    result = o3d.pipelines.registration.registration_icp(
        src,
        tgt,
        float(max_corr),
        init_T.astype(np.float64),
        estimation,
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(icp_iters)),
    )
    return np.asarray(result.transformation, dtype=np.float64)


def run_gicp(
    source: np.ndarray,
    target: np.ndarray,
    init_T: Optional[np.ndarray],
    max_corr: float,
    icp_iters: int,
) -> np.ndarray:
    src = make_pcd(source)
    tgt = make_pcd(target)
    estimate_normals(src, radius=max_corr * 2.0, max_nn=30)
    estimate_normals(tgt, radius=max_corr * 2.0, max_nn=30)

    if init_T is None:
        init_T = np.eye(4, dtype=np.float64)

    if not hasattr(o3d.pipelines.registration, "registration_generalized_icp"):
        raise RuntimeError("Open3D has no registration_generalized_icp. Please upgrade Open3D or skip gicp.")

    result = o3d.pipelines.registration.registration_generalized_icp(
        src,
        tgt,
        float(max_corr),
        init_T.astype(np.float64),
        o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(icp_iters)),
    )
    return np.asarray(result.transformation, dtype=np.float64)


def run_fpfh_ransac(
    source: np.ndarray,
    target: np.ndarray,
    voxel_size: float,
    ransac_n: int = 4,
    max_iter: int = 40000,
    confidence: float = 0.999,
) -> np.ndarray:
    src_down, src_fpfh = preprocess_fpfh(source, voxel_size)
    tgt_down, tgt_fpfh = preprocess_fpfh(target, voxel_size)

    dist_thresh = float(voxel_size) * 1.5

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down,
        tgt_down,
        src_fpfh,
        tgt_fpfh,
        True,
        dist_thresh,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        int(ransac_n),
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(int(max_iter), float(confidence)),
    )
    return np.asarray(result.transformation, dtype=np.float64)


def run_fgr(source: np.ndarray, target: np.ndarray, voxel_size: float) -> np.ndarray:
    src_down, src_fpfh = preprocess_fpfh(source, voxel_size)
    tgt_down, tgt_fpfh = preprocess_fpfh(target, voxel_size)

    dist_thresh = float(voxel_size) * 1.5

    if not hasattr(o3d.pipelines.registration, "registration_fgr_based_on_feature_matching"):
        raise RuntimeError("Open3D has no registration_fgr_based_on_feature_matching. Please upgrade Open3D or skip fgr.")

    option = o3d.pipelines.registration.FastGlobalRegistrationOption(
        maximum_correspondence_distance=dist_thresh
    )
    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        src_down,
        tgt_down,
        src_fpfh,
        tgt_fpfh,
        option,
    )
    return np.asarray(result.transformation, dtype=np.float64)


def run_method(source: np.ndarray, target: np.ndarray, method: str, args: argparse.Namespace) -> np.ndarray:
    method = method.lower()

    if method == "icp":
        return run_icp(source, target, None, args.max_corr, args.icp_iters, point_to_plane=False)

    if method == "icp_plane":
        return run_icp(source, target, None, args.max_corr, args.icp_iters, point_to_plane=True)

    if method == "gicp":
        return run_gicp(source, target, None, args.max_corr, args.icp_iters)

    if method == "fpfh_ransac":
        return run_fpfh_ransac(
            source,
            target,
            voxel_size=args.voxel_size,
            ransac_n=args.ransac_n,
            max_iter=args.ransac_max_iter,
            confidence=args.ransac_confidence,
        )

    if method == "fgr":
        return run_fgr(source, target, voxel_size=args.voxel_size)

    if method == "fpfh_ransac_icp":
        T0 = run_fpfh_ransac(
            source,
            target,
            voxel_size=args.voxel_size,
            ransac_n=args.ransac_n,
            max_iter=args.ransac_max_iter,
            confidence=args.ransac_confidence,
        )
        return run_icp(source, target, T0, args.max_corr, args.icp_iters, point_to_plane=False)

    if method == "fgr_icp":
        T0 = run_fgr(source, target, voxel_size=args.voxel_size)
        return run_icp(source, target, T0, args.max_corr, args.icp_iters, point_to_plane=False)

    raise ValueError(f"Unknown method: {method}")


# -----------------------------
# Aggregation / saving
# -----------------------------

def mean_or_nan(values: List[float]) -> float:
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values))


def summarize(rows: List[Dict]) -> Dict:
    valid = [r for r in rows if r.get("ok", False)]
    failed = [r for r in rows if not r.get("ok", False)]

    out = {
        "num_total": len(rows),
        "num_valid": len(valid),
        "num_failed": len(failed),
        "R_error": mean_or_nan([r["R_error"] for r in valid]),
        "t_error": mean_or_nan([r["t_error"] for r in valid]),
        "rmse": mean_or_nan([r["rmse"] for r in valid]),
        "recall": mean_or_nan([r["success"] for r in valid]) * 100.0,
    }

    by_cat = {}
    cats = sorted(set(r.get("category", "unknown") for r in valid))
    for c in cats:
        cr = [r for r in valid if r.get("category", "unknown") == c]
        by_cat[c] = {
            "num": len(cr),
            "R_error": mean_or_nan([r["R_error"] for r in cr]),
            "t_error": mean_or_nan([r["t_error"] for r in cr]),
            "rmse": mean_or_nan([r["rmse"] for r in cr]),
            "recall": mean_or_nan([r["success"] for r in cr]) * 100.0,
        }
    out["by_category"] = by_cat
    return out


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted(set().union(*[r.keys() for r in rows]))
    preferred = [
        "method", "split", "category", "sample_id", "pair_type", "npz",
        "ok", "R_error", "t_error", "rmse", "success", "time_sec", "error",
    ]
    keys = [k for k in preferred if k in keys] + [k for k in keys if k not in preferred]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--methods",
        type=str,
        default="icp,gicp,fpfh_ransac,fgr",
        help="Comma-separated methods: icp,icp_plane,gicp,fpfh_ransac,fgr,fpfh_ransac_icp,fgr_icp",
    )
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=-1, help="For quick debugging. -1 means all samples.")

    # Registration params for normalized coordinates
    parser.add_argument("--max_corr", type=float, default=0.08, help="ICP/GICP max correspondence distance in normalized coords.")
    parser.add_argument("--icp_iters", type=int, default=50)
    parser.add_argument("--voxel_size", type=float, default=0.03, help="Voxel size in normalized coords for FPFH/FGR.")
    parser.add_argument("--ransac_n", type=int, default=4)
    parser.add_argument("--ransac_max_iter", type=int, default=40000)
    parser.add_argument("--ransac_confidence", type=float, default=0.999)

    # Recall thresholds in normalized coords
    parser.add_argument("--r_thresh", type=float, default=5.0)
    parser.add_argument("--t_thresh", type=float, default=0.05)
    parser.add_argument("--rmse_thresh", type=float, default=0.05)

    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_manifest(data_root, args.split)
    if args.max_samples and args.max_samples > 0:
        records = records[: args.max_samples]

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    print(f"[Data] {data_root}")
    print(f"[Split] {args.split} samples={len(records)}")
    print(f"[Methods] {methods}")
    print(f"[Output] {out_dir}")
    print(f"[Thresholds] R<={args.r_thresh} deg, t<={args.t_thresh}, rmse<={args.rmse_thresh}")
    print(f"[Params] max_corr={args.max_corr}, voxel_size={args.voxel_size}, icp_iters={args.icp_iters}")

    all_summaries = {}

    for method in methods:
        rows: List[Dict] = []
        print("\n" + "=" * 80)
        print(f"[Run] {method}")
        print("=" * 80)

        for rec in tqdm(records, desc=method):
            npz_path = Path(rec["resolved_npz"])
            row = {
                "method": method,
                "split": args.split,
                "npz": str(npz_path),
                "category": rec.get("category", "unknown"),
                "sample_id": rec.get("sample_id", npz_path.stem),
                "pair_type": rec.get("pair_type", "unknown"),
            }
            t0 = time.time()
            try:
                source, target, T_gt, meta = load_npz_pair(npz_path)
                for k, v in meta.items():
                    row[k] = v

                T_pred = run_method(source, target, method, args)
                metrics = compute_metrics(
                    source,
                    T_pred,
                    T_gt,
                    r_thresh=args.r_thresh,
                    t_thresh=args.t_thresh,
                    rmse_thresh=args.rmse_thresh,
                )
                row.update(metrics)
                row["ok"] = True
                row["error"] = ""
                row["T_pred"] = json.dumps(T_pred.tolist())
            except Exception as e:
                row["ok"] = False
                row["error"] = repr(e)
                row["R_error"] = float("nan")
                row["t_error"] = float("nan")
                row["rmse"] = float("nan")
                row["success"] = 0.0

            row["time_sec"] = float(time.time() - t0)
            rows.append(row)

        summary = summarize(rows)
        all_summaries[method] = summary

        method_csv = out_dir / f"{args.split}_{method}_details.csv"
        method_json = out_dir / f"{args.split}_{method}_summary.json"
        write_csv(method_csv, rows)
        with open(method_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"[Summary] {method}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"[Saved] {method_csv}")
        print(f"[Saved] {method_json}")

    summary_path = out_dir / f"{args.split}_all_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)

    # Also write a compact CSV for the paper table.
    compact_rows = []
    for method, s in all_summaries.items():
        compact_rows.append({
            "method": method,
            "R_error": s["R_error"],
            "t_error": s["t_error"],
            "rmse": s["rmse"],
            "recall": s["recall"],
            "num_valid": s["num_valid"],
            "num_failed": s["num_failed"],
        })
    compact_csv = out_dir / f"{args.split}_compact_summary.csv"
    write_csv(compact_csv, compact_rows)

    print("\n[Done]")
    print(f"[All summary] {summary_path}")
    print(f"[Compact CSV] {compact_csv}")


if __name__ == "__main__":
    main()
