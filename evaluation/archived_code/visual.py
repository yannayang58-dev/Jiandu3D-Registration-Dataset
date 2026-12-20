# -*- coding: utf-8 -*-
"""
Single Jiandu fracture-face registration test + old-style Open3D visualization.

黄色 = transformed source / fracture_B
青色 = target / fracture_A

这个版本做了三件事：
1. 传统方法：ICP / GICP / FPFH-RANSAC+ICP / FGR+ICP
2. 深度学习：直接按 CHECKPOINTS 里写的权重加载，不再自动乱匹配
3. 可视化：所有方法都用原始 source/target 点云显示，不用下采样点云显示

需要同目录放：
- train_Jiandu_deep_pose.py
- sample_00054_B_to_A.npz
- 对应权重文件，例如 dcp_best.pt / prnet_best.pt / rpmnet_best.pt / rienet_best.pt / prnet_2048_best.pt
"""

import csv
import json
import math
import time
import importlib.util
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
import torch


# ============================================================
# 0. 路径配置：主要改这里
# ============================================================

BASE_DIR = Path(os.environ.get("JIANDU_LEGACY_CHECKPOINT_DIR", "checkpoints"))

SAMPLE_NPZ = BASE_DIR / "sample_00030_B_to_A.npz"
TRAIN_PY = Path(__file__).with_name("train_Jiandu_deep_pose.py")

OUT_DIR = BASE_DIR / "single_case_output"


# ============================================================
# 0.1 深度学习权重：不改权重文件名，只在这里写路径
# ============================================================
# 说明：
# - path 是首选权重路径。
# - fallback_paths 是备用路径。程序会按顺序找第一个存在的文件。
# - 如果你实际文件名不一样，只改 path 或 fallback_paths，不需要改模型代码。

CHECKPOINTS = {
    "DCP": {
        "path": BASE_DIR / "dcp_best.pt",
        "fallback_paths": [
            BASE_DIR / "best.pt",
            BASE_DIR / "model_best.pt",
            BASE_DIR / "dcp" / "best.pt",
        ],
        "model_name": "dcp",
        "n_points": 1024,
    },
    "PRNet": {
        "path": BASE_DIR / "prnet_best.pt",
        "fallback_paths": [
            BASE_DIR / "prnet" / "best.pt",
        ],
        "model_name": "prnet",
        "n_points": 1024,
    },
    "RPMNet": {
        "path": BASE_DIR / "rpmnet_best.pt",
        "fallback_paths": [
            BASE_DIR / "rpm_best.pt",
            BASE_DIR / "rpmnet" / "best.pt",
        ],
        "model_name": "rpmnet",
        "n_points": 1024,
    },
    "RIENet": {
        "path": BASE_DIR / "rienet_best.pt",
        "fallback_paths": [
            BASE_DIR / "rie_best.pt",
            BASE_DIR / "rienet" / "best.pt",
        ],
        "model_name": "rienet",
        "n_points": 1024,
    },
    "PRNet-2048": {
        "path": BASE_DIR / "prnet_2048_best.pt",
        "fallback_paths": [
            BASE_DIR / "prnet2048_best.pt",
            BASE_DIR / "prnet_2048" / "best.pt",
        ],
        "model_name": "prnet",
        "n_points": 2048,
    },
}


# ============================================================
# 1. 开关与参数
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RUN_TRADITIONAL = True
RUN_DEEP = True
RUN_DEEP_SAFE_ICP = True

SAVE_VIS = True
SHOW_VIS_WINDOW = True       # 本地 Windows 可以 True；只想保存图片就改成 False

VOXEL_SIZE = 0.03

ICP_MAX_CORR = 0.08
GICP_MAX_CORR = 0.12
GLOBAL_MAX_CORR = 0.08
FGR_MAX_CORR = 0.05
ICP_ITERS = 50

SAFE_ICP_MAX_CORR = 0.01
SAFE_ICP_ITERS = 10
SAFE_MAX_DELTA_R = 2.0
SAFE_MAX_DELTA_T = 0.02
SAFE_RMSE_RATIO = 1.05

R_THRESH = 5.0
T_THRESH = 0.05
RMSE_THRESH = 0.05

COLOR_SOURCE = [0.97, 0.77, 0.02]
COLOR_TARGET = [0.01, 0.73, 0.97]

VIS_WIDTH = 1400
VIS_HEIGHT = 900
VIS_POINT_SIZE = 4.0


# ============================================================
# 2. 数据与指标
# ============================================================

def load_npz(path: Path):
    data = np.load(path, allow_pickle=True)

    source = data["source"].astype(np.float64)
    target = data["target"].astype(np.float64)

    if "transform_gt" in data:
        T_gt = data["transform_gt"].astype(np.float64)
    else:
        R = data["R_gt"].astype(np.float64)
        t = data["t_gt"].astype(np.float64).reshape(3)
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3] = R
        T_gt[:3, 3] = t

    if not np.all(np.isfinite(source)):
        raise ValueError("source has NaN or Inf")
    if not np.all(np.isfinite(target)):
        raise ValueError("target has NaN or Inf")
    if not np.all(np.isfinite(T_gt)):
        raise ValueError("T_gt has NaN or Inf")

    return source, target, T_gt


def apply_T(points, T):
    return points @ T[:3, :3].T + T[:3, 3][None, :]


def rotation_error_deg(T_pred, T_gt):
    R_pred = T_pred[:3, :3]
    R_gt = T_gt[:3, :3]
    R_delta = R_pred @ R_gt.T
    cos_theta = (np.trace(R_delta) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def translation_error(T_pred, T_gt):
    return float(np.linalg.norm(T_pred[:3, 3] - T_gt[:3, 3]))


def pose_rmse(source, T_pred, T_gt):
    src_pred = apply_T(source, T_pred)
    src_gt = apply_T(source, T_gt)
    return float(np.sqrt(np.mean(np.sum((src_pred - src_gt) ** 2, axis=1))))


def make_pcd(points, color=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if color is not None:
        pcd.paint_uniform_color(color)
    return pcd


def nn_rmse(source, target, T_pred):
    src_t = apply_T(source, T_pred)
    tgt_pcd = make_pcd(target)
    tree = o3d.geometry.KDTreeFlann(tgt_pcd)

    dists = []
    for p in src_t:
        _, _, d2 = tree.search_knn_vector_3d(p, 1)
        dists.append(math.sqrt(d2[0]))

    dists = np.asarray(dists, dtype=np.float64)
    return float(np.sqrt(np.mean(dists ** 2)))


def eval_metrics(source, target, T_pred, T_gt):
    r = rotation_error_deg(T_pred, T_gt)
    t = translation_error(T_pred, T_gt)
    rmse = pose_rmse(source, T_pred, T_gt)
    nn = nn_rmse(source, target, T_pred)

    success = (r <= R_THRESH) and (t <= T_THRESH) and (rmse <= RMSE_THRESH)

    return {
        "R_error": r,
        "t_error": t,
        "RMSE": rmse,
        "NN_RMSE": nn,
        "Recall": 100.0 if success else 0.0,
        "Success": bool(success),
    }


def safe_name(name):
    return (
        name.replace(" ", "_")
        .replace("+", "plus")
        .replace("/", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
    )


def is_valid_T(T):
    if T is None:
        return False
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        return False
    if not np.all(np.isfinite(T)):
        return False

    R = T[:3, :3]
    det = np.linalg.det(R)
    if det < 0.1 or det > 10.0:
        return False

    return True


# ============================================================
# 3. Open3D 传统方法
# ============================================================

def estimate_normals(pcd, radius):
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=float(radius), max_nn=30)
    )
    return pcd


def preprocess(points, voxel_size):
    pcd = make_pcd(points)
    pcd_down = pcd.voxel_down_sample(float(voxel_size))
    estimate_normals(pcd_down, voxel_size * 2.5)
    return pcd_down


def compute_fpfh(pcd_down, voxel_size):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5.0, max_nn=100)
    )


def centroid_init(source, target):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = target.mean(axis=0) - source.mean(axis=0)
    return T


def adaptive_corr_list(source, target, final_corr):
    pts = np.vstack([source, target])
    diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
    diag = max(float(diag), 1e-6)

    return [
        max(0.50 * diag, final_corr),
        max(0.25 * diag, final_corr),
        max(0.10 * diag, final_corr),
        final_corr,
    ]


def run_icp(source, target, init=None, max_corr=ICP_MAX_CORR, iters=ICP_ITERS):
    """
    ICP：原始点云 + 质心初始化 + 多尺度 Point-to-Point ICP。
    可视化仍然用原始点云，不用下采样。
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if init is None:
        init = centroid_init(source, target)

    src = make_pcd(source)
    tgt = make_pcd(target)

    T = init.copy()
    last_result = None

    for corr in adaptive_corr_list(source, target, max_corr):
        result = o3d.pipelines.registration.registration_icp(
            src,
            tgt,
            float(corr),
            T,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(iters))
        )
        T = np.asarray(result.transformation, dtype=np.float64)
        last_result = result

    return T, {
        "fitness": float(last_result.fitness) if last_result is not None else 0.0,
        "inlier_rmse": float(last_result.inlier_rmse) if last_result is not None else 0.0,
        "init": "centroid",
        "mode": "multiscale_icp_full_points",
    }


def run_gicp(source, target, init=None, max_corr=GICP_MAX_CORR, iters=ICP_ITERS):
    """
    GICP：原始点云 + 质心初始化 + 多尺度 GICP。
    如果当前 Open3D 不支持 GICP，则退化为 ICP。
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if init is None:
        init = centroid_init(source, target)

    src = make_pcd(source)
    tgt = make_pcd(target)

    estimate_normals(src, max_corr * 5.0)
    estimate_normals(tgt, max_corr * 5.0)

    if not hasattr(o3d.pipelines.registration, "registration_generalized_icp"):
        print("[Warning] Open3D 没有 GICP，退化为 ICP")
        return run_icp(source, target, init=init, max_corr=max_corr, iters=iters)

    T = init.copy()
    last_result = None

    for corr in adaptive_corr_list(source, target, max_corr):
        result = o3d.pipelines.registration.registration_generalized_icp(
            src,
            tgt,
            float(corr),
            T,
            o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(iters))
        )
        T = np.asarray(result.transformation, dtype=np.float64)
        last_result = result

    return T, {
        "fitness": float(last_result.fitness) if last_result is not None else 0.0,
        "inlier_rmse": float(last_result.inlier_rmse) if last_result is not None else 0.0,
        "init": "centroid",
        "mode": "multiscale_gicp_full_points",
    }


def run_fpfh_ransac_icp(source, target):
    src_down = preprocess(source, VOXEL_SIZE)
    tgt_down = preprocess(target, VOXEL_SIZE)

    src_fpfh = compute_fpfh(src_down, VOXEL_SIZE)
    tgt_fpfh = compute_fpfh(tgt_down, VOXEL_SIZE)

    distance = max(GLOBAL_MAX_CORR, VOXEL_SIZE * 1.5)

    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down,
        tgt_down,
        src_fpfh,
        tgt_fpfh,
        False,
        float(distance),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        4,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(float(distance)),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(40000, 0.999),
    )

    T0 = np.asarray(result_ransac.transformation, dtype=np.float64)
    if not is_valid_T(T0):
        T0 = np.eye(4, dtype=np.float64)

    T, info = run_icp(source, target, init=T0, max_corr=GLOBAL_MAX_CORR, iters=ICP_ITERS)
    info["ransac_fitness"] = float(result_ransac.fitness)
    info["ransac_inlier_rmse"] = float(result_ransac.inlier_rmse)

    return T, info


def run_fgr_icp(source, target):
    src_down = preprocess(source, VOXEL_SIZE)
    tgt_down = preprocess(target, VOXEL_SIZE)

    src_fpfh = compute_fpfh(src_down, VOXEL_SIZE)
    tgt_fpfh = compute_fpfh(tgt_down, VOXEL_SIZE)

    try:
        option = o3d.pipelines.registration.FastGlobalRegistrationOption(
            maximum_correspondence_distance=float(FGR_MAX_CORR)
        )

        result_fgr = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
            src_down,
            tgt_down,
            src_fpfh,
            tgt_fpfh,
            option
        )

        T0 = np.asarray(result_fgr.transformation, dtype=np.float64)
        if not is_valid_T(T0):
            T0 = np.eye(4, dtype=np.float64)

        fgr_info = {
            "fgr_fitness": float(result_fgr.fitness),
            "fgr_inlier_rmse": float(result_fgr.inlier_rmse),
        }

    except Exception as e:
        print("[Warning] FGR failed:", repr(e))
        T0 = np.eye(4, dtype=np.float64)
        fgr_info = {"fgr_error": repr(e)}

    T, info = run_icp(source, target, init=T0, max_corr=FGR_MAX_CORR, iters=ICP_ITERS)
    info.update(fgr_info)

    return T, info


# ============================================================
# 4. 深度学习模型加载：按训练代码 build_model + 指定权重
# ============================================================

def import_train_module(train_py):
    if not train_py.exists():
        raise FileNotFoundError(f"找不到训练代码: {train_py}")

    spec = importlib.util.spec_from_file_location("train_Jiandu_deep_pose", str(train_py))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def choose_ckpt_path(cfg):
    candidates = [cfg["path"]] + list(cfg.get("fallback_paths", []))
    for p in candidates:
        p = Path(p)
        if p.exists():
            return p
    return Path(cfg["path"])


def extract_state_dict(ckpt):
    """
    从 checkpoint 中取出真正的 model state_dict。
    """
    if isinstance(ckpt, dict):
        for k in ["model_state_dict", "state_dict", "model", "net", "network", "module"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]

        if any(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt

    raise RuntimeError("checkpoint 中没有找到 state_dict")


def clean_state_dict(state):
    """
    去掉 DataParallel / model 包装前缀。
    """
    new_state = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("model."):
            nk = nk[len("model."):]
        new_state[nk] = v
    return new_state


def infer_emb_dims_from_state_dict(state):
    """
    从权重 shape 推断 emb_dims。
    你的报错里 checkpoint 是 256，当前模型是 512，所以这里不要写死 512。
    """
    # 优先从 head.mlp.0.weight 推断：输入维度一般是 4 * emb_dims + 12
    for k, v in state.items():
        if not torch.is_tensor(v):
            continue
        shape = tuple(v.shape)
        lk = k.lower()
        if "head" in lk and "mlp.0.weight" in lk and len(shape) == 2:
            in_dim = shape[1]
            if (in_dim - 12) % 4 == 0:
                emb = (in_dim - 12) // 4
                if emb in [64, 128, 256, 512, 768, 1024]:
                    return int(emb)

    # 再从 encoder / attention 的权重推断
    for k, v in state.items():
        if not torch.is_tensor(v):
            continue
        shape = tuple(v.shape)
        lk = k.lower()
        if len(shape) == 2 and shape[0] in [64, 128, 256, 512, 768, 1024]:
            if ("encoder" in lk or "blocks" in lk or "mlp" in lk) and "weight" in lk:
                return int(shape[0])

    return 256


def infer_n_blocks_from_state_dict(state):
    block_ids = []
    for k in state.keys():
        m = re.search(r"blocks\.(\d+)\.", k)
        if m:
            block_ids.append(int(m.group(1)))
    if block_ids:
        return max(block_ids) + 1
    return 2


def get_args_from_checkpoint_or_default(ckpt, model_name, n_points, emb_dims, n_blocks):
    """
    优先使用 checkpoint 里保存的 args/config。
    没保存时，构造和 train_Jiandu_deep_pose.py 兼容的 args。
    """
    if isinstance(ckpt, dict):
        for key in ["args", "config", "cfg", "opt"]:
            if key in ckpt:
                saved = ckpt[key]
                if isinstance(saved, dict):
                    args = SimpleNamespace(**saved)
                else:
                    args = saved

                if not hasattr(args, "model"):
                    args.model = model_name
                if not hasattr(args, "emb_dims"):
                    args.emb_dims = emb_dims
                if not hasattr(args, "ff_dims"):
                    args.ff_dims = emb_dims * 2
                if not hasattr(args, "n_blocks"):
                    args.n_blocks = n_blocks
                if not hasattr(args, "n_heads"):
                    args.n_heads = 4
                if not hasattr(args, "n_points"):
                    args.n_points = n_points
                if not hasattr(args, "num_points"):
                    args.num_points = n_points
                if not hasattr(args, "dropout"):
                    args.dropout = 0.0
                if not hasattr(args, "prnet_iters"):
                    args.prnet_iters = 3
                if not hasattr(args, "sinkhorn_iters"):
                    args.sinkhorn_iters = 5
                return args

    return SimpleNamespace(
        model=model_name,
        n_points=n_points,
        num_points=n_points,

        emb_dims=emb_dims,
        emb_dim=emb_dims,
        ff_dims=emb_dims * 2,

        n_blocks=n_blocks,
        num_blocks=n_blocks,
        n_heads=4,
        num_heads=4,
        dropout=0.0,

        # 必须和训练脚本 build_model(name, emb_dim, heads, n_blocks, prnet_iters, sinkhorn_iters) 对齐
        prnet_iters=3,
        sinkhorn_iters=5,

        pointer="transformer",
        head="svd",
        emb_nn="dgcnn",
        cycle=False,

        amp=False,
        device=DEVICE,

        use_normals=False,
        use_bidirectional_icp=False,
        icp_iterations=50,
        icp_tolerance=1e-6,
    )


def build_model_from_train_py(module, model_name, args):
    """
    按你训练脚本 train_Jiandu_deep_pose.py 的 build_model 方式创建模型。

    你的 train_Jiandu_deep_pose.py 里面 build_model 不是 build_model(args)，
    而是：
        build_model(name, emb_dim, heads, n_blocks, prnet_iters, sinkhorn_iters)

    所以这里必须按训练脚本的真实函数签名调用。
    """
    name = str(model_name).lower()
    emb_dim = int(getattr(args, "emb_dims", getattr(args, "emb_dim", 256)))
    heads = int(getattr(args, "n_heads", getattr(args, "num_heads", 4)))
    n_blocks = int(getattr(args, "n_blocks", getattr(args, "num_blocks", 2)))
    prnet_iters = int(getattr(args, "prnet_iters", 3))
    sinkhorn_iters = int(getattr(args, "sinkhorn_iters", 5))

    if hasattr(module, "build_model"):
        # 你的训练脚本就是这个形式：build_model(name, emb_dim, heads, n_blocks, prnet_iters, sinkhorn_iters)
        try:
            model = module.build_model(name, emb_dim, heads, n_blocks, prnet_iters, sinkhorn_iters)
            if isinstance(model, torch.nn.Module):
                return model
        except TypeError:
            # 兼容少数版本 build_model(args) 的写法
            model = module.build_model(args)
            if isinstance(model, torch.nn.Module):
                return model

    # 如果没有 build_model，就直接按类名和构造参数创建。
    if name == "dcp" and hasattr(module, "DCPModel"):
        return module.DCPModel(emb_dim=emb_dim, heads=heads, n_blocks=n_blocks)

    if name == "prnet" and hasattr(module, "PRNetModel"):
        return module.PRNetModel(emb_dim=emb_dim, heads=heads, n_iters=prnet_iters)

    if name == "rpmnet" and hasattr(module, "RPMNetModel"):
        return module.RPMNetModel(emb_dim=emb_dim, sinkhorn_iters=sinkhorn_iters)

    if name == "rienet" and hasattr(module, "RIENetStyleModel"):
        return module.RIENetStyleModel(emb_dim=emb_dim, heads=heads, n_blocks=n_blocks)

    available = [x for x in dir(module) if not x.startswith("_")]
    raise RuntimeError(
        f"无法创建模型: {model_name}\n"
        f"train_Jiandu_deep_pose.py 中可用名称前 80 个：{available[:80]}"
    )


def load_checkpoint_to_model(model, state, ckpt_path):
    """
    直接加载指定权重。
    如果 shape 不一致，说明模型 args 和权重不一致，不能继续测试。
    """
    state = clean_state_dict(state)
    model_state = model.state_dict()

    mismatched = []
    for k, v in state.items():
        if k in model_state and tuple(model_state[k].shape) != tuple(v.shape):
            mismatched.append((k, tuple(v.shape), tuple(model_state[k].shape)))

    if mismatched:
        msg = "\n".join(
            [f"{k}: ckpt={s1}, model={s2}" for k, s1, s2 in mismatched[:30]]
        )
        raise RuntimeError(
            f"权重和当前模型结构不一致，不能 test。\n"
            f"checkpoint = {ckpt_path}\n"
            f"前 30 个 mismatch:\n{msg}"
        )

    missing, unexpected = model.load_state_dict(state, strict=False)

    print(f"[Load CKPT] {ckpt_path}")
    print(f"            missing keys   : {len(missing)}")
    print(f"            unexpected keys: {len(unexpected)}")

    model.to(DEVICE)
    model.eval()
    return model


def sample_points(points, n_points, seed=0):
    points = np.asarray(points, dtype=np.float32)
    n = points.shape[0]
    rng = np.random.default_rng(seed)

    if n == n_points:
        return points

    if n > n_points:
        idx = rng.choice(n, size=n_points, replace=False)
    else:
        idx = rng.choice(n, size=n_points, replace=True)

    return points[idx]


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def extract_R_t_from_output(output):
    """
    兼容不同模型输出：
    - dict: R/t, R_pred/t_pred, T/T_pred
    - tuple/list: (R, t, ...)
    - tensor: 4x4 或 Bx4x4
    """

    if isinstance(output, dict):
        for k in ["T", "T_pred", "transform", "transformation", "pred_T"]:
            if k in output:
                T = to_numpy(output[k])
                if T.ndim == 3:
                    T = T[0]
                if T.shape == (4, 4):
                    return T[:3, :3], T[:3, 3]

        R = None
        t = None

        for k in ["R", "R_pred", "rot", "rotation", "pred_R", "rotation_pred"]:
            if k in output:
                R = output[k]
                break

        for k in ["t", "t_pred", "trans", "translation", "pred_t", "translation_pred"]:
            if k in output:
                t = output[k]
                break

        if R is not None and t is not None:
            R = to_numpy(R)
            t = to_numpy(t)

            if R.ndim == 3:
                R = R[0]
            if t.ndim == 2:
                t = t[0]

            return R, t.reshape(3)

    if isinstance(output, (tuple, list)):
        # 情况 1：直接 (R, t, ...)
        if len(output) >= 2:
            R = to_numpy(output[0])
            t = to_numpy(output[1])

            if R.ndim == 3:
                R = R[0]
            if t.ndim == 2:
                t = t[0]

            if R.shape == (3, 3) and t.size == 3:
                return R, t.reshape(3)

        # 情况 2：第一个输出就是 T
        if len(output) >= 1:
            T = to_numpy(output[0])
            if T.ndim == 3:
                T = T[0]
            if T.shape == (4, 4):
                return T[:3, :3], T[:3, 3]

    if isinstance(output, torch.Tensor):
        arr = output.detach().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]
        if arr.shape == (4, 4):
            return arr[:3, :3], arr[:3, 3]

    raise RuntimeError(
        "无法从模型输出中解析 R,t。请打印 model(source,target) 的输出结构。"
    )


def run_deep_model(module, method_label, cfg, source, target):
    ckpt_path = choose_ckpt_path(cfg)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{method_label} 权重不存在: {ckpt_path}")

    model_name = cfg["model_name"]
    n_points = cfg["n_points"]

    ckpt = torch.load(str(ckpt_path), map_location=DEVICE)
    state = extract_state_dict(ckpt)
    state = clean_state_dict(state)

    emb_dims = infer_emb_dims_from_state_dict(state)
    n_blocks = infer_n_blocks_from_state_dict(state)

    print(f"\n[Deep Test] {method_label}")
    print(f"  model_name = {model_name}")
    print(f"  n_points   = {n_points}")
    print(f"  emb_dims   = {emb_dims}")
    print(f"  n_blocks   = {n_blocks}")
    print(f"  ckpt       = {ckpt_path}")

    args = get_args_from_checkpoint_or_default(
        ckpt=ckpt,
        model_name=model_name,
        n_points=n_points,
        emb_dims=emb_dims,
        n_blocks=n_blocks,
    )

    model = build_model_from_train_py(module, model_name, args)
    model = load_checkpoint_to_model(model, state, ckpt_path)

    src_in = sample_points(source, n_points, seed=123)
    tgt_in = sample_points(target, n_points, seed=456)

    src_tensor = torch.from_numpy(src_in).float().unsqueeze(0).to(DEVICE)
    tgt_tensor = torch.from_numpy(tgt_in).float().unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        try:
            output = model(src_tensor, tgt_tensor)  # B,N,3
        except Exception:
            output = model(
                src_tensor.transpose(1, 2).contiguous(),
                tgt_tensor.transpose(1, 2).contiguous(),
            )  # B,3,N

    R, t = extract_R_t_from_output(output)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)

    if not is_valid_T(T):
        raise RuntimeError(f"{method_label} 输出了非法 T")

    return T, {
        "checkpoint": str(ckpt_path),
        "model_name": model_name,
        "n_points": n_points,
        "emb_dims": emb_dims,
        "n_blocks": n_blocks,
    }


# ============================================================
# 5. Safe-ICP
# ============================================================

def delta_rotation_deg(T_new, T_old):
    R_delta = T_new[:3, :3] @ T_old[:3, :3].T
    cos_theta = (np.trace(R_delta) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def safe_icp_refine(source, target, T_init):
    before_nn = nn_rmse(source, target, T_init)

    T_icp, info = run_icp(
        source,
        target,
        init=T_init,
        max_corr=SAFE_ICP_MAX_CORR,
        iters=SAFE_ICP_ITERS,
    )

    after_nn = nn_rmse(source, target, T_icp)

    dR = delta_rotation_deg(T_icp, T_init)
    dt = float(np.linalg.norm(T_icp[:3, 3] - T_init[:3, 3]))

    accept = True
    if dR > SAFE_MAX_DELTA_R:
        accept = False
    if dt > SAFE_MAX_DELTA_T:
        accept = False
    if after_nn > before_nn * SAFE_RMSE_RATIO:
        accept = False

    if accept:
        return T_icp, {
            "safe_accepted": True,
            "before_nn_rmse": before_nn,
            "after_nn_rmse": after_nn,
            "delta_R": dR,
            "delta_t": dt,
            **info,
        }

    return T_init.copy(), {
        "safe_accepted": False,
        "before_nn_rmse": before_nn,
        "after_nn_rmse": after_nn,
        "delta_R": dR,
        "delta_t": dt,
        **info,
    }


# ============================================================
# 6. 可视化：用原始点云，不下采样
# ============================================================

def to_o3d_pcd(points_or_pcd):
    if isinstance(points_or_pcd, o3d.geometry.PointCloud):
        return o3d.geometry.PointCloud(points_or_pcd)

    pts = np.asarray(points_or_pcd, dtype=np.float64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    return pcd


def visualize_registration_old_style(
    source,
    target,
    T_est,
    method_name,
    save_path=None,
    color_source=COLOR_SOURCE,
    color_target=COLOR_TARGET,
):
    """
    黄色 = transformed source
    青色 = target
    """
    src_vis = to_o3d_pcd(source)
    tgt_vis = to_o3d_pcd(target)

    src_vis.colors = o3d.utility.Vector3dVector(
        np.tile(color_source, (len(src_vis.points), 1))
    )
    tgt_vis.colors = o3d.utility.Vector3dVector(
        np.tile(color_target, (len(tgt_vis.points), 1))
    )

    src_vis.transform(T_est)

    vis = o3d.visualization.Visualizer()
    ok = vis.create_window(
        window_name=f"{method_name}",
        width=VIS_WIDTH,
        height=VIS_HEIGHT,
        visible=True,
    )

    if not ok:
        print(f"[Vis failed] {method_name}")
        return

    vis.add_geometry(src_vis)
    vis.add_geometry(tgt_vis)

    opt = vis.get_render_option()
    if opt is not None:
        opt.background_color = np.asarray([1.0, 1.0, 1.0])
        opt.point_size = float(VIS_POINT_SIZE)

    ctr = vis.get_view_control()
    ctr.set_zoom(0.75)

    vis.poll_events()
    vis.update_renderer()
    time.sleep(0.2)

    if save_path is not None:
        vis.capture_screen_image(str(save_path), do_render=True)
        print(f"[Saved vis] {save_path}")

    if SHOW_VIS_WINDOW:
        print(f"[Window] {method_name}: 黄色=source，青色=target，关闭窗口继续")
        vis.run()

    vis.destroy_window()


def visualize_result(source, target, T, method_name, save_path):
    if not SAVE_VIS:
        return

    visualize_registration_old_style(
        source=source,
        target=target,
        T_est=T,
        method_name=method_name,
        save_path=save_path,
    )


# ============================================================
# 7. 保存与打印
# ============================================================

def print_header():
    print("=" * 115)
    print(f"{'Group':<22} {'Method':<26} {'R_error':>10} {'t_error':>10} {'RMSE':>10} {'NN_RMSE':>10} {'Recall':>10} {'Time':>8}")
    print("-" * 115)


def print_row(row):
    print(
        f"{row['Group']:<22} "
        f"{row['Method']:<26} "
        f"{row['R_error']:>10.3f} "
        f"{row['t_error']:>10.4f} "
        f"{row['RMSE']:>10.4f} "
        f"{row['NN_RMSE']:>10.4f} "
        f"{row['Recall']:>9.2f}% "
        f"{row['Time']:>8.3f}"
    )


def add_result(rows, group, method, source, target, T_pred, T_gt, elapsed, extra=None):
    metrics = eval_metrics(source, target, T_pred, T_gt)

    row = {
        "Group": group,
        "Method": method,
        **metrics,
        "Time": elapsed,
        "Extra": extra or {},
        "T": T_pred,
    }

    rows.append(row)

    T_path = OUT_DIR / f"{safe_name(method)}_T.txt"
    np.savetxt(T_path, T_pred, fmt="%.10f")

    vis_path = OUT_DIR / f"{safe_name(method)}.png"
    visualize_result(source, target, T_pred, method, vis_path)

    print_row(row)


def save_results(rows):
    csv_path = OUT_DIR / "single_case_results.csv"
    json_path = OUT_DIR / "single_case_results.json"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Group",
            "Method",
            "R_error",
            "t_error",
            "RMSE",
            "NN_RMSE",
            "Recall",
            "Success",
            "Time",
            "Extra",
        ])

        for r in rows:
            writer.writerow([
                r.get("Group", ""),
                r.get("Method", ""),
                f"{r.get('R_error', np.nan):.6f}",
                f"{r.get('t_error', np.nan):.6f}",
                f"{r.get('RMSE', np.nan):.6f}",
                f"{r.get('NN_RMSE', np.nan):.6f}",
                f"{r.get('Recall', np.nan):.2f}",
                r.get("Success", ""),
                f"{r.get('Time', np.nan):.4f}",
                json.dumps(r.get("Extra", {}), ensure_ascii=False),
            ])

    json_ready = []
    for r in rows:
        rr = dict(r)
        if "T" in rr:
            rr["T"] = np.asarray(rr["T"]).tolist()
        json_ready.append(rr)

    json_path.write_text(
        json.dumps(json_ready, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n[Saved]")
    print(csv_path)
    print(json_path)


# ============================================================
# 8. 主程序
# ============================================================

def print_checkpoint_status():
    print("\n[Checkpoint status]")
    for method_label, cfg in CHECKPOINTS.items():
        p = choose_ckpt_path(cfg)
        print(f"  {method_label:<12} -> {p if p.exists() else 'MISSING: ' + str(p)}")
    print()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 115)
    print("Single Jiandu fracture-face registration test")
    print("=" * 115)
    print("[Base dir]", BASE_DIR)
    print("[Sample]", SAMPLE_NPZ)
    print("[Train py]", TRAIN_PY)
    print("[Device]", DEVICE)
    print("[Out dir]", OUT_DIR)

    print_checkpoint_status()

    if not SAMPLE_NPZ.exists():
        raise FileNotFoundError(f"样本不存在: {SAMPLE_NPZ}")

    source, target, T_gt = load_npz(SAMPLE_NPZ)

    print("[Source]", source.shape)
    print("[Target]", target.shape)
    print()

    rows = []
    deep_T_cache = {}

    print_header()

    # Reference
    t0 = time.time()
    add_result(
        rows,
        "Reference",
        "Before",
        source,
        target,
        np.eye(4, dtype=np.float64),
        T_gt,
        time.time() - t0,
    )

    t0 = time.time()
    add_result(
        rows,
        "Reference",
        "GT",
        source,
        target,
        T_gt,
        T_gt,
        time.time() - t0,
    )

    # Traditional
    if RUN_TRADITIONAL:
        traditional_methods = [
            ("Traditional", "ICP", lambda: run_icp(source, target, max_corr=ICP_MAX_CORR, iters=ICP_ITERS)),
            ("Traditional", "GICP", lambda: run_gicp(source, target, max_corr=GICP_MAX_CORR, iters=ICP_ITERS)),
            ("Traditional", "FPFH-RANSAC + ICP", lambda: run_fpfh_ransac_icp(source, target)),
            ("Traditional", "FGR + ICP", lambda: run_fgr_icp(source, target)),
        ]

        for group, method, fn in traditional_methods:
            try:
                t0 = time.time()
                T, info = fn()
                elapsed = time.time() - t0

                if not is_valid_T(T):
                    raise RuntimeError("invalid T")

                add_result(rows, group, method, source, target, T, T_gt, elapsed, extra=info)

            except Exception as e:
                print(f"{group:<22} {method:<26} ERROR: {repr(e)}")

    # Deep：只跑一层循环，直接按 CHECKPOINTS 里的路径加载权重
    if RUN_DEEP:
        module = import_train_module(TRAIN_PY)

        for method_label, cfg in CHECKPOINTS.items():
            try:
                t0 = time.time()
                T, extra = run_deep_model(
                    module=module,
                    method_label=method_label,
                    cfg=cfg,
                    source=source,
                    target=target,
                )
                elapsed = time.time() - t0

                deep_T_cache[method_label] = T

                add_result(
                    rows,
                    "Learning",
                    method_label,
                    source,
                    target,
                    T,
                    T_gt,
                    elapsed,
                    extra=extra,
                )

            except Exception as e:
                print(f"{'Learning':<22} {method_label:<26} ERROR: {repr(e)}")

    # Deep + Safe-ICP
    if RUN_DEEP_SAFE_ICP:
        for method_label, T_base in deep_T_cache.items():
            try:
                t0 = time.time()
                T_refined, info = safe_icp_refine(source, target, T_base)
                elapsed = time.time() - t0

                add_result(
                    rows,
                    "Learning + Safe-ICP",
                    f"{method_label} + Safe-ICP",
                    source,
                    target,
                    T_refined,
                    T_gt,
                    elapsed,
                    extra=info,
                )

            except Exception as e:
                print(f"{'Learning + Safe-ICP':<22} {method_label + ' + Safe-ICP':<26} ERROR: {repr(e)}")

    print("=" * 115)

    save_results(rows)

    print("\n完成。")
    print("输出目录：", OUT_DIR)


if __name__ == "__main__":
    main()
