#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compare_fracture_realism_nested.py

用途：
    比较真实简牍断裂面与合成断裂面在特征空间中的相似性。

针对你的当前目录结构：
    合成根目录：data/synthetic_without
        ├── long
        │   ├── without_texture_0
        │   ├── without_texture_1
        │   ├── without_texture_2
        │   ├── without_texture_3
        │   └── without_texture_4
        ├── mixed
        ├── oblique
        └── trans

    脚本只收集每个样本的 fracture 点云 / mesh：
        1) 优先收集 sample_x/fracture 文件夹里的 .ply
        2) 例如 sample_0000/fracture/fracture_A.ply 和 fracture_B.ply
        3) 不再对整个 without_texture_x 递归 rglob，避免异常坏目录导致 WinError 123

输出：
    features_all.csv
    distribution_report.csv
    distribution_report_by_subset.csv
    synthetic_nearest_real.csv
    summary_by_synthetic_folder.csv
    bad_synthetic_top.csv
    synthetic_folder_inventory.csv
    real_real_baseline.json
    plots/

依赖：
    pip install numpy pandas open3d matplotlib scipy

说明：
    - 路径已经写死在 CONFIG 区域。
    - 如果真实断裂面路径不是 data/scanned_fractures，只需要改 REAL_ROOT 这一行。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scipy.stats import wasserstein_distance, ks_2samp
except Exception:
    wasserstein_distance = None
    ks_2samp = None

try:
    from scipy.ndimage import gaussian_filter
except Exception:
    gaussian_filter = None

try:
    from sklearn.preprocessing import QuantileTransformer
except Exception:
    QuantileTransformer = None



# ============================================================
# 0. 路径写死区域：你主要改这里
# ============================================================

# 真实断裂面文件夹。这里按你之前说的 real_fracture_main 写死。
# 如果你真实断裂面实际在别的盘，比如 data/scanned_fractures，就只改这一行。
REAL_ROOT = Path(r"data/scanned_fractures")

# 合成数据总文件夹：截图里就是这个路径。
SYN_ROOT = Path(r"data/synthetic_without")

# 输出结果文件夹。
OUT_ROOT = Path(r"out/fracture_realism")

# 合成数据第一层四个文件夹。
SYN_MODES = ["long", "mixed", "oblique", "trans"]

# 每个第一层文件夹下面的五个文件夹。
SYN_SUBSETS = [f"without_texture_{i}" for i in range(5)]

# 只比较 fracture。一般不要改。
FRACTURE_DIR_NAMES = {"fracture_faces", "fracture_face", "fractures", "fracture"}
FRACTURE_NAME_KEYWORDS = ("fracture",)

# 排除明显不是断裂面的点云。注意：只有在文件不在 fracture_faces 文件夹时才使用这个排除。
NON_FRACTURE_NAME_KEYWORDS = (
    "complete", "intact", "whole", "full",
    "lower", "upper", "source", "target",
    "fragment", "fragments", "part",
    "mesh", "preview",
)


# ============================================================
# 1. 文件读取与 fracture 文件收集
# ============================================================

def ensure_dir(path: str | Path):
    os.makedirs(str(path), exist_ok=True)


def has_bad_windows_name(name: str) -> bool:
    """
    Windows 下有些异常临时目录/坏目录名会导致 pathlib.rglob 直接崩溃，
    例如报错里的 ?\x07。这里提前跳过这些目录名。
    """
    bad_chars = set('<>:"/\\|?*')
    return any((ord(ch) < 32) or (ch in bad_chars) for ch in str(name))


def safe_iter_dirs(folder: Path) -> List[Path]:
    """只列当前层子文件夹；遇到异常目录直接跳过，不递归。"""
    folder = Path(folder)
    out: List[Path] = []
    try:
        with os.scandir(str(folder)) as it:
            for ent in it:
                try:
                    if has_bad_windows_name(ent.name):
                        continue
                    if ent.is_dir(follow_symlinks=False):
                        out.append(Path(ent.path))
                except OSError as e:
                    print(f"[SKIP] 无法访问目录项: {folder} / {getattr(ent, 'name', '')}: {e}")
    except OSError as e:
        print(f"[SKIP] 无法扫描目录: {folder}: {e}")
    return sorted(out, key=lambda p: p.name.lower())


def list_ply_direct(folder: Path) -> List[Path]:
    """
    只列当前目录下的 .ply 文件，不进入子目录。
    这是为了避免 sample_x/fracture 下面有异常坏目录时 rglob 崩溃。
    """
    folder = Path(folder)
    out: List[Path] = []
    if not folder.exists():
        return out
    try:
        with os.scandir(str(folder)) as it:
            for ent in it:
                try:
                    if has_bad_windows_name(ent.name):
                        continue
                    if ent.is_file(follow_symlinks=False) and ent.name.lower().endswith(".ply"):
                        out.append(Path(ent.path))
                except OSError as e:
                    print(f"[SKIP] 无法访问文件项: {folder} / {getattr(ent, 'name', '')}: {e}")
    except OSError as e:
        print(f"[SKIP] 无法扫描目录: {folder}: {e}")
    return sorted(out, key=lambda p: p.name.lower())


def safe_rglob_ply(root: Path) -> List[Path]:
    """
    安全递归查找 .ply。不会用 pathlib.rglob，因为 rglob 遇到坏目录会直接停止。
    这个只作为兜底扫描使用；合成数据主路径会直接找 sample_x/fracture/*.ply。
    """
    root = Path(root)
    out: List[Path] = []

    def _onerror(e: OSError):
        print(f"[SKIP] 递归扫描跳过异常路径: {e}")

    for dirpath, dirnames, filenames in os.walk(str(root), topdown=True, onerror=_onerror, followlinks=False):
        # 原地删掉坏目录名，避免继续往里面走。
        dirnames[:] = [d for d in dirnames if not has_bad_windows_name(d)]
        for fn in filenames:
            if has_bad_windows_name(fn):
                continue
            if fn.lower().endswith(".ply"):
                out.append(Path(dirpath) / fn)
    return sorted(out, key=lambda p: str(p).lower())


def normalize_part(s: str) -> str:
    return str(s).lower().replace("-", "_")


def path_has_fracture_dir(path: Path) -> bool:
    parts = {normalize_part(p) for p in path.parts}
    return any(d in parts for d in FRACTURE_DIR_NAMES)


def is_fracture_ply(path: Path) -> bool:
    """
    判断一个 ply 是否应该作为 fracture surface 比较。
    规则：
        - 在 fracture_faces / fracture 文件夹里：直接认为是断裂面
        - 否则：文件名必须包含 fracture，同时排除 complete/lower/upper/fragment 等普通点云
    """
    if path.suffix.lower() != ".ply":
        return False

    name = normalize_part(path.name)

    if path_has_fracture_dir(path):
        return True

    if not any(k in name for k in FRACTURE_NAME_KEYWORDS):
        return False

    if any(k in name for k in NON_FRACTURE_NAME_KEYWORDS):
        return False

    return True


def infer_sample_id(path: Path) -> str:
    """
    从路径/文件名里尽量解析样本编号。
    支持：pair_0001、sample_0001、0001、fracture_A_0001 等。
    """
    text = "/".join(path.parts)

    patterns = [
        r"pair[_\- ]?(\d+)",
        r"sample[_\- ]?(\d+)",
        r"without_texture[_\- ]?(\d+)",
        r"fracture[_\- ]?[ab]?[_\- ]?(\d+)",
        r"(\d{4,6})",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return m.group(1).zfill(4)
    return path.stem


def infer_face_id(path: Path) -> str:
    name = path.stem.lower()
    if re.search(r"(^|[_\-])a($|[_\-])", name) or "fracture_a" in name:
        return "A"
    if re.search(r"(^|[_\-])b($|[_\-])", name) or "fracture_b" in name:
        return "B"
    return "unknown"


def collect_real_fracture_files(real_root: Path) -> List[Dict[str, str]]:
    """
    收集真实断裂面。
    如果真实文件夹本身已经只放 fracture，就会全部收集 .ply；
    如果里面混有其他点云，则优先按 fracture 规则过滤。
    这里不用 pathlib.rglob，避免 Windows 异常坏目录导致程序中断。
    """
    all_ply = safe_rglob_ply(real_root)
    frac_ply = [p for p in all_ply if is_fracture_ply(p)]

    # 如果一个都没筛出来，说明真实文件夹可能本来就是断裂面专用文件夹，退回收集全部 ply。
    files = frac_ply if len(frac_ply) > 0 else all_ply

    items = []
    for p in files:
        items.append({
            "group": "real",
            "mode": "real",
            "subset": "real",
            "sample_id": infer_sample_id(p),
            "face_id": infer_face_id(p),
            "file": str(p),
            "name": p.name,
        })
    return items


def collect_synthetic_fracture_files(syn_root: Path) -> Tuple[List[Dict[str, str]], pd.DataFrame]:
    """
    按你的实际结构收集合成 fracture：

        data/synthetic_without/trans/without_texture_0/sample_0000/fracture/fracture_A.ply
        data/synthetic_without/trans/without_texture_0/sample_0000/fracture/fracture_B.ply

    关键修改：
        - 不再对 without_texture_x 整体 rglob("*.ply")；
        - 只进入每个 sample_x 的 fracture / fracture_faces 文件夹；
        - 只读取 fracture_A / fracture_B 这类 .ply；
        - 遇到坏目录名，例如 ?\x07，直接跳过，不让程序崩溃。
    """
    items: List[Dict[str, str]] = []
    inv_rows = []

    for mode in SYN_MODES:
        mode_dir = syn_root / mode
        if not mode_dir.exists():
            inv_rows.append({
                "mode": mode,
                "subset": "",
                "folder": str(mode_dir),
                "exists": False,
                "sample_folder_count": 0,
                "fracture_ply_count": 0,
                "note": "mode folder missing",
            })
            print(f"[WARN] 合成大类文件夹不存在: {mode_dir}")
            continue

        for subset in SYN_SUBSETS:
            subset_dir = mode_dir / subset
            if not subset_dir.exists():
                inv_rows.append({
                    "mode": mode,
                    "subset": subset,
                    "folder": str(subset_dir),
                    "exists": False,
                    "sample_folder_count": 0,
                    "fracture_ply_count": 0,
                    "note": "subset folder missing",
                })
                print(f"[WARN] 合成子文件夹不存在: {subset_dir}")
                continue

            # 你的结构就是 sample_0000, sample_0001, ...
            sample_dirs = [p for p in safe_iter_dirs(subset_dir) if p.name.lower().startswith("sample_")]

            # 兜底：如果以后不是 sample_ 命名，就把当前层所有子文件夹当作样本。
            if len(sample_dirs) == 0:
                sample_dirs = safe_iter_dirs(subset_dir)

            frac_ply: List[Path] = []
            samples_without_fracture = 0

            for sample_dir in sample_dirs:
                sample_frac: List[Path] = []

                # 优先只找样本下的 fracture 文件夹。这里不递归，避免坏目录。
                for frac_dir_name in ["fracture", "fracture_faces", "fractures", "fracture_face"]:
                    frac_dir = sample_dir / frac_dir_name
                    if frac_dir.exists():
                        sample_frac.extend(list_ply_direct(frac_dir))

                # 如果样本下面没有 fracture 文件夹，就只在 sample 当前层找名字含 fracture 的 ply。
                if len(sample_frac) == 0:
                    sample_frac.extend([p for p in list_ply_direct(sample_dir) if is_fracture_ply(p)])

                # 去重并排序。
                seen = set()
                sample_frac_unique: List[Path] = []
                for p in sorted(sample_frac, key=lambda x: x.name.lower()):
                    sp = str(p).lower()
                    if sp not in seen:
                        seen.add(sp)
                        sample_frac_unique.append(p)

                if len(sample_frac_unique) == 0:
                    samples_without_fracture += 1
                    continue

                for p in sample_frac_unique:
                    # 这里再加一道保险：必须是 fracture_A/B 或位于 fracture 文件夹内。
                    if not is_fracture_ply(p):
                        continue
                    frac_ply.append(p)
                    items.append({
                        "group": "synthetic",
                        "mode": mode,
                        "subset": subset,
                        "sample_id": infer_sample_id(p),
                        "face_id": infer_face_id(p),
                        "file": str(p),
                        "name": p.name,
                    })

            inv_rows.append({
                "mode": mode,
                "subset": subset,
                "folder": str(subset_dir),
                "exists": True,
                "sample_folder_count": len(sample_dirs),
                "fracture_ply_count": len(frac_ply),
                "samples_without_fracture": samples_without_fracture,
                "note": "direct sample/fracture scan",
            })

            print(
                f"[SCAN] {mode}/{subset}: "
                f"samples={len(sample_dirs)}, fracture ply={len(frac_ply)}, "
                f"samples_without_fracture={samples_without_fracture}"
            )

    inv_df = pd.DataFrame(inv_rows)
    return items, inv_df


def read_points(path: str) -> np.ndarray:
    """
    读取 PLY。
    兼容 point cloud / mesh。
    """
    path = str(path)

    # 先按 mesh 读。
    mesh = o3d.io.read_triangle_mesh(path)
    if mesh is not None and len(mesh.vertices) > 0:
        pts = np.asarray(mesh.vertices, dtype=np.float64)
        if len(pts) > 0:
            return clean_points(pts)

    # 再按 point cloud 读。
    pcd = o3d.io.read_point_cloud(path)
    pts = np.asarray(pcd.points, dtype=np.float64)

    if len(pts) == 0:
        raise ValueError(f"Empty point cloud: {path}")

    return clean_points(pts)


def clean_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    mask = np.isfinite(pts).all(axis=1)
    pts = pts[mask]

    if len(pts) == 0:
        return pts

    # 简单去重，避免 CloudCompare 或 mesh 顶点重复。
    pts = np.unique(np.round(pts, decimals=6), axis=0)
    return pts


# ============================================================
# 2. PCA 局部坐标与 height map
# ============================================================

def pca_local_coordinates(pts: np.ndarray) -> np.ndarray:
    """
    把任意方向断裂面转换到局部坐标：
        local[:,0] = u
        local[:,1] = v
        local[:,2] = h
    其中 h 是最小方差方向，用作高度起伏。
    """
    pts0 = pts - pts.mean(axis=0, keepdims=True)

    _, _, vt = np.linalg.svd(pts0, full_matrices=False)
    local = pts0 @ vt.T

    ranges = np.ptp(local, axis=0)
    order = np.argsort(ranges)[::-1]

    u_axis = order[0]
    v_axis = order[1]
    h_axis = order[2]

    local2 = np.stack(
        [local[:, u_axis], local[:, v_axis], local[:, h_axis]],
        axis=1,
    )

    local2[:, 2] -= np.mean(local2[:, 2])
    return local2


def make_height_map(
    local_pts: np.ndarray,
    grid_size: int = 128,
    min_points_per_cell: int = 1,
) -> Tuple[np.ndarray, float]:
    u = local_pts[:, 0]
    v = local_pts[:, 1]
    h = local_pts[:, 2]

    u_min, u_max = np.percentile(u, [1, 99])
    v_min, v_max = np.percentile(v, [1, 99])

    u_clip = np.clip(u, u_min, u_max)
    v_clip = np.clip(v, v_min, v_max)

    uu = (u_clip - u_min) / max(u_max - u_min, 1e-9)
    vv = (v_clip - v_min) / max(v_max - v_min, 1e-9)

    xi = np.clip((uu * (grid_size - 1)).astype(np.int32), 0, grid_size - 1)
    yi = np.clip((vv * (grid_size - 1)).astype(np.int32), 0, grid_size - 1)

    H_sum = np.zeros((grid_size, grid_size), dtype=np.float64)
    H_cnt = np.zeros((grid_size, grid_size), dtype=np.int32)

    for x, y, z in zip(xi, yi, h):
        H_sum[y, x] += z
        H_cnt[y, x] += 1

    H = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    valid = H_cnt >= min_points_per_cell
    H[valid] = H_sum[valid] / H_cnt[valid]

    if np.any(valid):
        H[valid] -= np.nanmean(H[valid])

    valid_ratio = float(np.sum(valid) / H.size)
    return H, valid_ratio


def fill_nan_mean(H: np.ndarray) -> np.ndarray:
    out = H.copy()
    valid = np.isfinite(out)
    if not np.any(valid):
        return np.zeros_like(out)
    out[~valid] = np.nanmean(out)
    return out


# ============================================================
# 3. 特征提取
# ============================================================

def roughness_features(H: np.ndarray) -> Dict[str, float]:
    valid = np.isfinite(H)

    if not np.any(valid):
        return {
            "Sa": np.nan,
            "Sq": np.nan,
            "Sz": np.nan,
            "Ssk": np.nan,
            "Sku": np.nan,
        }

    z = H[valid].astype(np.float64)
    z = z - np.mean(z)
    std = np.std(z) + 1e-12

    return {
        "Sa": float(np.mean(np.abs(z))),
        "Sq": float(np.sqrt(np.mean(z ** 2))),
        "Sz": float(np.max(z) - np.min(z)),
        "Ssk": float(np.mean((z / std) ** 3)),
        "Sku": float(np.mean((z / std) ** 4)),
    }


def fft_features(H: np.ndarray) -> Dict[str, float]:
    Hf = fill_nan_mean(H)
    Hf = Hf - np.mean(Hf)

    F = np.fft.fftshift(np.fft.fft2(Hf))
    P = np.abs(F) ** 2

    h, w = P.shape
    yy, xx = np.meshgrid(
        np.linspace(-1, 1, h),
        np.linspace(-1, 1, w),
        indexing="ij",
    )
    rr = np.sqrt(xx ** 2 + yy ** 2)

    mask = rr > 0.03
    total = float(np.sum(P[mask]) + 1e-12)

    low = float(np.sum(P[(rr >= 0.03) & (rr < 0.15)]) / total)
    mid = float(np.sum(P[(rr >= 0.15) & (rr < 0.40)]) / total)
    high = float(np.sum(P[rr >= 0.40]) / total)

    return {
        "fft_low": low,
        "fft_mid": mid,
        "fft_high": high,
    }



# ============================================================
# 3.1 视觉形貌特征：低通 height map 后再做 PCA
# ============================================================

def _fallback_gaussian_filter(H: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    scipy 不可用时的简易低通滤波备用方案。
    优先仍然建议安装 scipy，因为 scipy.ndimage.gaussian_filter 更稳定。
    """
    H = np.asarray(H, dtype=np.float64)
    radius = max(int(round(3 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel = kernel / (kernel.sum() + 1e-12)

    tmp = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=H)
    out = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=1, arr=tmp)
    return out


def preprocess_for_visual_morphology(H: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """
    视觉形貌预处理：
        1. NaN 用均值填充；
        2. height map 中心化和标准化；
        3. Gaussian low-pass，弱化高频局部尖锐噪声；
        4. 再次标准化。

    这个分支只用于 visual_morphology_pca_lowpass.png，
    不影响原始 full statistical PCA 和 nearest-real distance。
    """
    H2 = np.asarray(H, dtype=np.float64).copy()
    valid = np.isfinite(H2)

    if not np.any(valid):
        return np.zeros_like(H2)

    H2[~valid] = np.nanmean(H2)

    H2 = H2 - np.mean(H2)
    H2 = H2 / (np.std(H2) + 1e-8)

    if gaussian_filter is not None:
        H2 = gaussian_filter(H2, sigma=sigma)
    else:
        H2 = _fallback_gaussian_filter(H2, sigma=sigma)

    H2 = H2 - np.mean(H2)
    H2 = H2 / (np.std(H2) + 1e-8)

    return H2


def visual_morphology_features(H: np.ndarray) -> Dict[str, float]:
    """
    低通视觉形貌特征。

    目的：用于展示肉眼更敏感的宏观断裂形貌，而不是局部高频曲率差异。
    因此这里不使用 curv_mean / plane_residual_mean / 原始 fft_high。
    """
    H2 = preprocess_for_visual_morphology(H, sigma=2.0)

    z = H2.ravel().astype(np.float64)
    z = z - np.mean(z)
    std = np.std(z) + 1e-8

    gy, gx = np.gradient(H2)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    F = np.fft.fftshift(np.fft.fft2(H2))
    P = np.abs(F) ** 2

    h, w = P.shape
    yy, xx = np.meshgrid(
        np.linspace(-1, 1, h),
        np.linspace(-1, 1, w),
        indexing="ij",
    )
    rr = np.sqrt(xx ** 2 + yy ** 2)

    total = float(np.sum(P[rr > 0.03]) + 1e-12)
    very_low = float(np.sum(P[(rr >= 0.03) & (rr < 0.12)]) / total)
    low_mid = float(np.sum(P[(rr >= 0.12) & (rr < 0.30)]) / total)

    return {
        "vm_abs_mean": float(np.mean(np.abs(z))),
        "vm_p95_p05": float(np.percentile(z, 95) - np.percentile(z, 5)),
        "vm_skew": float(np.mean((z / std) ** 3)),
        "vm_kurt": float(np.mean((z / std) ** 4)),
        "vm_grad_mean": float(np.mean(grad_mag)),
        "vm_grad_std": float(np.std(grad_mag)),
        "vm_very_low_fft": very_low,
        "vm_low_mid_fft": low_mid,
    }


def local_geometry_features(
    local_pts: np.ndarray,
    max_sample: int = 1800,
    k: int = 30,
    seed: int = 0,
) -> Dict[str, float]:
    """
    计算局部曲率、局部平面残差、法向变化。
    """
    pts = np.asarray(local_pts, dtype=np.float64)

    if len(pts) < max(k + 2, 50):
        return {
            "curv_mean": np.nan,
            "curv_std": np.nan,
            "curv_p95": np.nan,
            "plane_residual_mean": np.nan,
            "normal_var": np.nan,
            "normal_z_std": np.nan,
        }

    rng = np.random.default_rng(seed)
    if len(pts) > max_sample:
        sample_idx = rng.choice(len(pts), size=max_sample, replace=False)
        pts_s = pts[sample_idx]
    else:
        pts_s = pts

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    tree = o3d.geometry.KDTreeFlann(pcd)

    curvs = []
    residuals = []
    normals = []

    for p in pts_s:
        _, idx, _ = tree.search_knn_vector_3d(p, k)
        nb = pts[np.asarray(idx, dtype=np.int64)]

        if len(nb) < 5:
            continue

        nb0 = nb - nb.mean(axis=0, keepdims=True)
        cov = (nb0.T @ nb0) / max(len(nb0) - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)

        eigvals = np.sort(np.maximum(eigvals, 0.0))
        denom = float(np.sum(eigvals) + 1e-12)

        curv = float(eigvals[0] / denom)
        residual = float(np.sqrt(eigvals[0]))

        normal = eigvecs[:, 0]
        if normal[2] < 0:
            normal = -normal

        curvs.append(curv)
        residuals.append(residual)
        normals.append(normal)

    if len(curvs) == 0:
        return {
            "curv_mean": np.nan,
            "curv_std": np.nan,
            "curv_p95": np.nan,
            "plane_residual_mean": np.nan,
            "normal_var": np.nan,
            "normal_z_std": np.nan,
        }

    curvs = np.asarray(curvs, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)

    mean_n = normals.mean(axis=0)
    mean_n = mean_n / (np.linalg.norm(mean_n) + 1e-12)

    dots = np.abs(normals @ mean_n)
    normal_var = float(np.mean(1.0 - dots))

    return {
        "curv_mean": float(np.mean(curvs)),
        "curv_std": float(np.std(curvs)),
        "curv_p95": float(np.percentile(curvs, 95)),
        "plane_residual_mean": float(np.mean(residuals)),
        "normal_var": normal_var,
        "normal_z_std": float(np.std(normals[:, 2])),
    }


def shape_features(local_pts: np.ndarray, H_valid_ratio: float) -> Dict[str, float]:
    u_range = float(np.ptp(local_pts[:, 0]))
    v_range = float(np.ptp(local_pts[:, 1]))
    h_range = float(np.ptp(local_pts[:, 2]))

    aspect = max(u_range, v_range) / max(min(u_range, v_range), 1e-9)

    return {
        "n_points": int(len(local_pts)),
        "u_range": u_range,
        "v_range": v_range,
        "h_range": h_range,
        "aspect_ratio": float(aspect),
        "heightmap_valid_ratio": float(H_valid_ratio),
    }


def extract_features(path: str, grid_size: int = 128, seed: int = 0) -> Dict[str, float]:
    pts = read_points(path)

    if len(pts) < 50:
        raise ValueError(f"Too few points: {path}")

    local = pca_local_coordinates(pts)
    H, valid_ratio = make_height_map(local, grid_size=grid_size)

    feat: Dict[str, float] = {}
    feat.update(shape_features(local, valid_ratio))
    feat.update(roughness_features(H))
    feat.update(fft_features(H))
    feat.update(local_geometry_features(local, seed=seed))

    # 新增：只用于 low-pass visual morphology PCA 的视觉形貌特征。
    # 不放进 FEATURE_COLUMNS，所以不会影响原始 full statistical PCA / nearest-real distance。
    feat.update(visual_morphology_features(H))

    return feat


# ============================================================
# 4. 批量特征
# ============================================================

FEATURE_COLUMNS = [
    "u_range",
    "v_range",
    "h_range",
    "aspect_ratio",
    "heightmap_valid_ratio",
    "Sa",
    "Sq",
    "Sz",
    "Ssk",
    "Sku",
    "fft_low",
    "fft_mid",
    "fft_high",
    "curv_mean",
    "curv_std",
    "curv_p95",
    "plane_residual_mean",
    "normal_var",
    "normal_z_std",
]

META_COLUMNS = [
    "group", "mode", "subset", "sample_id", "face_id", "file", "name"
]


def build_feature_table(
    real_items: List[Dict[str, str]],
    syn_items: List[Dict[str, str]],
    grid_size: int,
) -> pd.DataFrame:
    rows = []

    all_items = real_items + syn_items
    for i, item in enumerate(all_items):
        path = item["file"]
        group = item["group"]
        try:
            feat = extract_features(path, grid_size=grid_size, seed=i)
            row = dict(item)
            row.update(feat)
            rows.append(row)
            print(
                f"[OK] {group:9s} {i + 1:05d}/{len(all_items):05d} "
                f"{item.get('mode', '')}/{item.get('subset', '')}: {os.path.basename(path)}"
            )
        except Exception as e:
            print(f"[BAD] {group:9s} {path}: {e}")

    if len(rows) == 0:
        raise RuntimeError("没有成功提取任何特征，请检查输入文件夹。")

    return pd.DataFrame(rows)


# ============================================================
# 5. 分布报告
# ============================================================

def distribution_report(df: pd.DataFrame) -> pd.DataFrame:
    real = df[df["group"] == "real"]
    syn = df[df["group"] == "synthetic"]

    if len(real) == 0 or len(syn) == 0:
        raise RuntimeError("真实数据或合成数据为空，无法做分布比较。")

    rows = []

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            continue

        r = real[col].astype(float).replace([np.inf, -np.inf], np.nan).dropna().values
        s = syn[col].astype(float).replace([np.inf, -np.inf], np.nan).dropna().values

        if len(r) == 0 or len(s) == 0:
            continue

        row = {
            "feature": col,
            "real_count": int(len(r)),
            "synthetic_count": int(len(s)),
            "real_mean": float(np.mean(r)),
            "synthetic_mean": float(np.mean(s)),
            "mean_abs_diff": float(abs(np.mean(r) - np.mean(s))),
            "real_std": float(np.std(r)),
            "synthetic_std": float(np.std(s)),
            "std_abs_diff": float(abs(np.std(r) - np.std(s))),
            "real_median": float(np.median(r)),
            "synthetic_median": float(np.median(s)),
        }

        if wasserstein_distance is not None:
            row["wasserstein"] = float(wasserstein_distance(r, s))
        else:
            row["wasserstein"] = np.nan

        if ks_2samp is not None:
            ks = ks_2samp(r, s)
            row["ks_stat"] = float(ks.statistic)
            row["ks_pvalue"] = float(ks.pvalue)
        else:
            row["ks_stat"] = np.nan
            row["ks_pvalue"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def distribution_report_by_subset(df: pd.DataFrame) -> pd.DataFrame:
    real_df = df[df["group"] == "real"].copy()
    syn_df = df[df["group"] == "synthetic"].copy()

    rows = []
    for (mode, subset), syn_part in syn_df.groupby(["mode", "subset"], sort=True):
        tmp = pd.concat([real_df, syn_part], ignore_index=True)
        try:
            rep = distribution_report(tmp)
        except Exception as e:
            print(f"[WARN] 分布报告失败 {mode}/{subset}: {e}")
            continue
        rep.insert(0, "mode", mode)
        rep.insert(1, "subset", subset)
        rows.append(rep)

    if len(rows) == 0:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


# ============================================================
# 6. 每个合成样本最近真实样本
# ============================================================

def prepare_feature_matrix(df: pd.DataFrame):
    real = df[df["group"] == "real"].copy()
    syn = df[df["group"] == "synthetic"].copy()

    if len(real) == 0:
        raise RuntimeError("真实数据为空，无法计算最近真实样本。")
    if len(syn) == 0:
        raise RuntimeError("合成数据为空，无法计算最近真实样本。")

    X_real = real[FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], np.nan)
    X_syn = syn[FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], np.nan)

    real_median = X_real.median(axis=0)
    real_mean = X_real.mean(axis=0)
    real_std = X_real.std(axis=0).replace(0, 1.0)

    X_real = X_real.fillna(real_median)
    X_syn = X_syn.fillna(real_median)

    Z_real = (X_real - real_mean) / real_std
    Z_syn = (X_syn - real_mean) / real_std

    Z_real = Z_real.replace([np.inf, -np.inf], 0).fillna(0)
    Z_syn = Z_syn.replace([np.inf, -np.inf], 0).fillna(0)

    return real, syn, Z_real.values, Z_syn.values


def pairwise_min_distances(
    A: np.ndarray,
    B: np.ndarray,
    batch: int = 2048,
):
    min_dist = np.full(len(A), np.inf, dtype=np.float64)
    min_idx = np.full(len(A), -1, dtype=np.int64)

    B2 = np.sum(B ** 2, axis=1)[None, :]

    for start in range(0, len(A), batch):
        end = min(start + batch, len(A))
        Ai = A[start:end]
        A2 = np.sum(Ai ** 2, axis=1)[:, None]

        D2 = A2 + B2 - 2.0 * (Ai @ B.T)
        D2 = np.maximum(D2, 0.0)

        idx = np.argmin(D2, axis=1)
        dist = np.sqrt(D2[np.arange(len(Ai)), idx])

        min_dist[start:end] = dist
        min_idx[start:end] = idx

    return min_dist, min_idx


def topk_mean_distances(
    A: np.ndarray,
    B: np.ndarray,
    k: int = 5,
    batch: int = 1024,
):
    k = min(k, len(B))
    out = np.full(len(A), np.nan, dtype=np.float64)

    B2 = np.sum(B ** 2, axis=1)[None, :]

    for start in range(0, len(A), batch):
        end = min(start + batch, len(A))
        Ai = A[start:end]
        A2 = np.sum(Ai ** 2, axis=1)[:, None]

        D2 = A2 + B2 - 2.0 * (Ai @ B.T)
        D2 = np.maximum(D2, 0.0)
        D = np.sqrt(D2)

        part = np.partition(D, kth=k - 1, axis=1)[:, :k]
        out[start:end] = np.mean(part, axis=1)

    return out


def real_real_baseline(Z_real: np.ndarray) -> Dict[str, float]:
    n = len(Z_real)

    if n < 2:
        return {
            "real_nn_p50": np.nan,
            "real_nn_p90": np.nan,
            "real_nn_p95": np.nan,
            "real_nn_p99": np.nan,
        }

    D2 = (
        np.sum(Z_real ** 2, axis=1)[:, None]
        + np.sum(Z_real ** 2, axis=1)[None, :]
        - 2.0 * (Z_real @ Z_real.T)
    )
    D2 = np.maximum(D2, 0.0)
    D = np.sqrt(D2)
    np.fill_diagonal(D, np.inf)

    nn = np.min(D, axis=1)

    return {
        "real_nn_p50": float(np.percentile(nn, 50)),
        "real_nn_p90": float(np.percentile(nn, 90)),
        "real_nn_p95": float(np.percentile(nn, 95)),
        "real_nn_p99": float(np.percentile(nn, 99)),
    }


def nearest_real_report(df: pd.DataFrame, topk: int = 5) -> Tuple[pd.DataFrame, Dict[str, float]]:
    real, syn, Z_real, Z_syn = prepare_feature_matrix(df)

    min_dist, min_idx = pairwise_min_distances(Z_syn, Z_real)
    topk_mean = topk_mean_distances(Z_syn, Z_real, k=topk)

    baseline = real_real_baseline(Z_real)
    p95 = baseline.get("real_nn_p95", np.nan)
    p99 = baseline.get("real_nn_p99", np.nan)

    rows = []
    for i in range(len(syn)):
        nearest_j = int(min_idx[i])
        d = float(min_dist[i])

        rows.append({
            "mode": syn.iloc[i]["mode"],
            "subset": syn.iloc[i]["subset"],
            "synthetic_sample_id": syn.iloc[i]["sample_id"],
            "synthetic_face_id": syn.iloc[i]["face_id"],
            "synthetic_file": syn.iloc[i]["file"],
            "synthetic_name": syn.iloc[i]["name"],
            "nearest_real_sample_id": real.iloc[nearest_j]["sample_id"],
            "nearest_real_face_id": real.iloc[nearest_j]["face_id"],
            "nearest_real_file": real.iloc[nearest_j]["file"],
            "nearest_real_name": real.iloc[nearest_j]["name"],
            "nearest_real_distance": d,
            f"top{topk}_mean_distance": float(topk_mean[i]),
            "within_real_nn_p95": bool(d <= p95) if np.isfinite(p95) else False,
            "within_real_nn_p99": bool(d <= p99) if np.isfinite(p99) else False,
        })

    return pd.DataFrame(rows), baseline


def summarize_by_synthetic_folder(nearest_df: pd.DataFrame, topk: int) -> pd.DataFrame:
    rows = []
    topk_col = f"top{topk}_mean_distance"

    for (mode, subset), part in nearest_df.groupby(["mode", "subset"], sort=True):
        d = part["nearest_real_distance"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        tk = part[topk_col].astype(float).replace([np.inf, -np.inf], np.nan).dropna()

        rows.append({
            "mode": mode,
            "subset": subset,
            "n_fracture_surfaces": int(len(part)),
            "nearest_distance_mean": float(d.mean()) if len(d) else np.nan,
            "nearest_distance_median": float(d.median()) if len(d) else np.nan,
            "nearest_distance_p90": float(np.percentile(d, 90)) if len(d) else np.nan,
            "nearest_distance_p95": float(np.percentile(d, 95)) if len(d) else np.nan,
            f"top{topk}_mean_distance_mean": float(tk.mean()) if len(tk) else np.nan,
            "within_real_nn_p95_ratio": float(part["within_real_nn_p95"].mean()) if len(part) else np.nan,
            "within_real_nn_p99_ratio": float(part["within_real_nn_p99"].mean()) if len(part) else np.nan,
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. 可视化
# ============================================================

def plot_feature_boxplots(df: pd.DataFrame, out_dir: str | Path):
    ensure_dir(out_dir)

    key_features = [
        "Sa",
        "Sq",
        "Sz",
        "curv_mean",
        "plane_residual_mean",
        "normal_var",
        "fft_low",
        "fft_mid",
        "fft_high",
    ]

    for feat in key_features:
        if feat not in df.columns:
            continue

        real = df[df["group"] == "real"][feat].astype(float).dropna().values
        syn = df[df["group"] == "synthetic"][feat].astype(float).dropna().values

        if len(real) == 0 or len(syn) == 0:
            continue

        plt.figure(figsize=(5, 4))
        plt.boxplot([real, syn], labels=["real", "synthetic"], showfliers=False)
        plt.title(f"{feat}: real vs synthetic")
        plt.ylabel(feat)
        plt.tight_layout()
        plt.savefig(os.path.join(str(out_dir), f"boxplot_{feat}.png"), dpi=200)
        plt.close()


def plot_nearest_hist(nearest_df: pd.DataFrame, baseline: Dict[str, float], out_dir: str | Path):
    ensure_dir(out_dir)

    d = nearest_df["nearest_real_distance"].astype(float).dropna().values

    plt.figure(figsize=(6, 4))
    plt.hist(d, bins=40, alpha=0.85)

    p95 = baseline.get("real_nn_p95", np.nan)
    p99 = baseline.get("real_nn_p99", np.nan)

    if np.isfinite(p95):
        plt.axvline(p95, linestyle="--", label="real NN p95")
    if np.isfinite(p99):
        plt.axvline(p99, linestyle="--", label="real NN p99")

    plt.xlabel("Nearest-real distance in standardized feature space")
    plt.ylabel("Synthetic fracture surface count")
    plt.title("Synthetic-to-real nearest distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(str(out_dir), "nearest_real_distance_hist.png"), dpi=200)
    plt.close()


def plot_pca_feature_space(df: pd.DataFrame, out_dir: str | Path):
    ensure_dir(out_dir)

    real, syn, Z_real, Z_syn = prepare_feature_matrix(df)

    X = np.vstack([Z_real, Z_syn])
    labels = np.array(["real"] * len(Z_real) + ["synthetic"] * len(Z_syn))

    X0 = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X0, full_matrices=False)
    Y = X0 @ vt[:2].T

    plt.figure(figsize=(6, 5))

    mask_r = labels == "real"
    mask_s = labels == "synthetic"

    plt.scatter(Y[mask_s, 0], Y[mask_s, 1], s=8, alpha=0.35, label="synthetic")
    plt.scatter(Y[mask_r, 0], Y[mask_r, 1], s=18, alpha=0.85, label="real")

    plt.xlabel("Feature PCA-1")
    plt.ylabel("Feature PCA-2")
    plt.title("Feature-space overlap: real vs synthetic")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(str(out_dir), "feature_space_pca.png"), dpi=220)
    plt.close()



VISUAL_FEATURE_COLUMNS = [
    "vm_abs_mean",
    "vm_p95_p05",
    "vm_skew",
    "vm_kurt",
    "vm_grad_mean",
    "vm_grad_std",
    "vm_very_low_fft",
    "vm_low_mid_fft",
]


def balanced_sample_for_plot(
    df: pd.DataFrame,
    max_per_group: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """
    只用于画图的平衡抽样。
    合成样本通常远多于真实样本，不平衡会导致蓝色点云压住整张图。
    CSV 统计和 nearest distance 仍然使用全部样本。
    """
    rng = np.random.default_rng(seed)
    parts = []

    for g in ["real", "synthetic"]:
        sub = df[df["group"] == g]
        if len(sub) > max_per_group:
            idx = rng.choice(sub.index.values, size=max_per_group, replace=False)
            parts.append(sub.loc[idx])
        else:
            parts.append(sub)

    return pd.concat(parts, axis=0).reset_index(drop=True)


def prepare_visual_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    为 low-pass visual PCA 准备矩阵。
    优先使用 QuantileTransformer，减少长尾和极端点对 PCA 的支配。
    """
    missing = [c for c in VISUAL_FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"缺少 visual morphology 特征列: {missing}")

    X = df[VISUAL_FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(axis=0))

    if QuantileTransformer is not None and len(X) >= 10:
        qt = QuantileTransformer(
            n_quantiles=min(200, len(X)),
            output_distribution="normal",
            random_state=0,
        )
        Z = qt.fit_transform(X)
    else:
        med = X.median(axis=0)
        q25 = X.quantile(0.25, axis=0)
        q75 = X.quantile(0.75, axis=0)
        iqr = (q75 - q25).replace(0, 1.0)
        Z = ((X - med) / iqr).values

    Z = np.asarray(Z, dtype=np.float64)
    Z = np.clip(Z, -3.0, 3.0)

    labels = df["group"].values
    return labels, Z


def plot_visual_morphology_pca_lowpass(df: pd.DataFrame, out_dir: str | Path):
    """
    新增图：low-pass visual morphology PCA。

    输出：
        plots/visual_morphology_pca_lowpass.png

    注意：
        这张图只说明低通后的宏观视觉形貌重叠，
        不替代 feature_space_pca.png 的 full statistical PCA。
    """
    ensure_dir(out_dir)

    df_plot = balanced_sample_for_plot(df, max_per_group=500, seed=0)
    labels, X = prepare_visual_feature_matrix(df_plot)

    X0 = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X0, full_matrices=False)
    Y = X0 @ vt[:2].T

    plt.figure(figsize=(6.8, 5.6))

    mask_s = labels == "synthetic"
    mask_r = labels == "real"

    plt.scatter(Y[mask_s, 0], Y[mask_s, 1], s=18, alpha=0.30, label="synthetic")
    plt.scatter(Y[mask_r, 0], Y[mask_r, 1], s=42, alpha=0.85, label="real")

    plt.xlabel("Low-pass visual PCA-1")
    plt.ylabel("Low-pass visual PCA-2")
    plt.title("Low-pass visual morphology overlap")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(str(out_dir), "visual_morphology_pca_lowpass.png")
    plt.savefig(out_path, dpi=240)
    plt.close()


def plot_folder_distance_bar(summary_df: pd.DataFrame, out_dir: str | Path):
    ensure_dir(out_dir)
    if len(summary_df) == 0:
        return

    labels = [f"{r.mode}/{r.subset}" for r in summary_df.itertuples()]
    y = summary_df["nearest_distance_median"].astype(float).values

    plt.figure(figsize=(max(8, len(labels) * 0.45), 4.8))
    plt.bar(np.arange(len(labels)), y)
    plt.xticks(np.arange(len(labels)), labels, rotation=60, ha="right")
    plt.ylabel("Median nearest-real distance")
    plt.title("Synthetic folder realism ranking")
    plt.tight_layout()
    plt.savefig(os.path.join(str(out_dir), "folder_median_nearest_distance.png"), dpi=220)
    plt.close()


# ============================================================
# 8. 主函数
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    # 不传参数时，默认使用上面写死的路径。
    ap.add_argument("--real_dir", default=str(REAL_ROOT), help="真实断裂面文件夹")
    ap.add_argument("--syn_dir", default=str(SYN_ROOT), help="合成数据根目录，即包含 long/mixed/oblique/trans 的文件夹")
    ap.add_argument("--out", default=str(OUT_ROOT), help="输出目录")

    ap.add_argument("--grid_size", type=int, default=128)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--bad_top", type=int, default=200)

    args = ap.parse_args()

    real_root = Path(args.real_dir)
    syn_root = Path(args.syn_dir)
    out_dir = Path(args.out)

    ensure_dir(out_dir)
    plot_dir = out_dir / "plots"
    ensure_dir(plot_dir)

    print("=" * 80)
    print("路径检查")
    print(f"真实断裂面根目录: {real_root}")
    print(f"合成数据根目录:   {syn_root}")
    print(f"输出目录:         {out_dir}")
    print("=" * 80)

    if not real_root.exists():
        raise RuntimeError(f"真实断裂面文件夹不存在，请改 REAL_ROOT: {real_root}")
    if not syn_root.exists():
        raise RuntimeError(f"合成数据根目录不存在，请改 SYN_ROOT: {syn_root}")

    real_items = collect_real_fracture_files(real_root)
    syn_items, inv_df = collect_synthetic_fracture_files(syn_root)

    inv_path = out_dir / "synthetic_folder_inventory.csv"
    inv_df.to_csv(inv_path, index=False, encoding="utf-8-sig")

    print("=" * 80)
    print(f"真实 fracture 数量: {len(real_items)}")
    print(f"合成 fracture 数量: {len(syn_items)}")
    print(f"合成文件夹扫描表: {inv_path}")
    print("=" * 80)

    if len(real_items) == 0:
        raise RuntimeError("真实断裂面文件夹里没有找到 .ply。")
    if len(syn_items) == 0:
        raise RuntimeError("合成数据里没有找到 fracture .ply，请检查 fracture_faces 或文件名是否包含 fracture。")

    # 1. 提取特征
    df = build_feature_table(
        real_items=real_items,
        syn_items=syn_items,
        grid_size=args.grid_size,
    )
    feature_path = out_dir / "features_all.csv"
    df.to_csv(feature_path, index=False, encoding="utf-8-sig")

    # 2. 整体分布报告
    dist_df = distribution_report(df)
    dist_path = out_dir / "distribution_report.csv"
    dist_df.to_csv(dist_path, index=False, encoding="utf-8-sig")

    # 3. 每个大类/子文件夹单独和真实数据比较
    dist_subset_df = distribution_report_by_subset(df)
    dist_subset_path = out_dir / "distribution_report_by_subset.csv"
    dist_subset_df.to_csv(dist_subset_path, index=False, encoding="utf-8-sig")

    # 4. 每个合成 fracture 找最近真实 fracture
    nearest_df, baseline = nearest_real_report(df, topk=args.topk)
    nearest_path = out_dir / "synthetic_nearest_real.csv"
    nearest_df.to_csv(nearest_path, index=False, encoding="utf-8-sig")

    # 5. 每个合成子文件夹的汇总
    summary_df = summarize_by_synthetic_folder(nearest_df, topk=args.topk)
    summary_path = out_dir / "summary_by_synthetic_folder.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    # 6. 最不像真实的合成 fracture
    bad_df = nearest_df.sort_values("nearest_real_distance", ascending=False).head(args.bad_top)
    bad_path = out_dir / "bad_synthetic_top.csv"
    bad_df.to_csv(bad_path, index=False, encoding="utf-8-sig")

    # 7. 真实-真实最近邻基线
    baseline_path = out_dir / "real_real_baseline.json"
    with open(baseline_path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)

    # 8. 图
    plot_feature_boxplots(df, plot_dir)
    plot_nearest_hist(nearest_df, baseline, plot_dir)

    # 原始 full statistical PCA：保留，适合放补充材料。
    plot_pca_feature_space(df, plot_dir)

    # 新增 low-pass visual morphology PCA：更接近肉眼看到的宏观形貌，适合主文尝试。
    plot_visual_morphology_pca_lowpass(df, plot_dir)

    plot_folder_distance_bar(summary_df, plot_dir)

    print("\n完成。输出文件：")
    print(f"  {feature_path}")
    print(f"  {dist_path}")
    print(f"  {dist_subset_path}")
    print(f"  {nearest_path}")
    print(f"  {summary_path}")
    print(f"  {bad_path}")
    print(f"  {baseline_path}")
    print(f"  {inv_path}")
    print(f"  {plot_dir}")

    print("\n真实-真实最近邻基线：")
    for k, v in baseline.items():
        print(f"  {k}: {v}")

    ratio95 = nearest_df["within_real_nn_p95"].mean()
    ratio99 = nearest_df["within_real_nn_p99"].mean()
    print("\n整体合成样本落在真实最近邻范围内的比例：")
    print(f"  within real NN p95: {ratio95:.3f}")
    print(f"  within real NN p99: {ratio99:.3f}")

    print("\n每个合成文件夹汇总：")
    show_cols = [
        "mode", "subset", "n_fracture_surfaces",
        "nearest_distance_median", "within_real_nn_p95_ratio", "within_real_nn_p99_ratio",
    ]
    print(summary_df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
