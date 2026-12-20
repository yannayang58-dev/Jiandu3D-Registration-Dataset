#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pose-supervised deep registration baselines for Jiandu fracture-face registration.

Data format expected from modelnet40_style.py:
    data_root/
        train_manifest.json
        val_manifest.json
        test_manifest.json
        train/<category>/*.npz
        val/<category>/*.npz
        test/<category>/*.npz

Each .npz should contain:
    source: [N, 3]  # fracture_B or fracture_M
    target: [N, 3]  # fracture_A
    R_gt:   [3, 3]
    t_gt:   [3]
    transform_gt: [4, 4] optional

Training objective:
    source = fracture_B / fracture_M
    target = fracture_A
    model predicts R_pred, t_pred for source -> target.
    loss = R_loss + t_loss + transformed-source alignment loss.

Models included:
    dcp     : DCP-style encoder + cross attention + soft correspondence + SVD
    rpmnet  : RPMNet-style annealed Sinkhorn matching + SVD
    prnet   : PRNet-style iterative pose refinement
    rienet  : RIE-style geometry-augmented encoder + cross attention + SVD

Important:
    These are practical pose-supervised baselines adapted to your .npz format,
    not line-by-line official reimplementations of the original papers.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ============================================================
# Basic utils
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def make_transform(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    B = R.shape[0]
    T = torch.eye(4, device=R.device, dtype=R.dtype).unsqueeze(0).repeat(B, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T


def transform_points(points: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    # points: [B, N, 3], R: [B, 3, 3], t: [B, 3]
    return torch.bmm(points, R.transpose(1, 2)) + t[:, None, :]


def compose_transform(R_delta: torch.Tensor, t_delta: torch.Tensor,
                      R_old: torch.Tensor, t_old: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # x_old = R_old x + t_old; x_new = R_delta x_old + t_delta
    R_new = torch.bmm(R_delta, R_old)
    t_new = torch.bmm(R_delta, t_old.unsqueeze(-1)).squeeze(-1) + t_delta
    return R_new, t_new


def safe_acos(x: torch.Tensor) -> torch.Tensor:
    return torch.acos(torch.clamp(x, -1.0 + 1e-6, 1.0 - 1e-6))


def rotation_geodesic_error_deg(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    # geodesic angle in degrees
    R_rel = torch.bmm(R_pred.transpose(1, 2), R_gt)
    trace = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    cos = (trace - 1.0) / 2.0
    return safe_acos(cos) * (180.0 / math.pi)


def rotation_geodesic_loss(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    return rotation_geodesic_error_deg(R_pred, R_gt).mean() / 180.0


def rmse_to_gt_pose(source: torch.Tensor,
                    R_pred: torch.Tensor, t_pred: torch.Tensor,
                    R_gt: torch.Tensor, t_gt: torch.Tensor) -> torch.Tensor:
    src_pred = transform_points(source, R_pred, t_pred)
    src_gt = transform_points(source, R_gt, t_gt)
    return torch.sqrt(torch.mean(torch.sum((src_pred - src_gt) ** 2, dim=-1), dim=1) + 1e-12)


def trimmed_chamfer(src_trans: torch.Tensor,
                    target: torch.Tensor,
                    keep_ratio: float = 0.8,
                    max_points: int = 768) -> torch.Tensor:
    """
    Robust one-way/symmetric chamfer. It does NOT assume point-to-point correspondence.
    keep_ratio removes far outliers. This is suitable for fracture faces with non-identical sampling.
    """
    B, Ns, _ = src_trans.shape
    Nt = target.shape[1]

    if Ns > max_points:
        idx = torch.randperm(Ns, device=src_trans.device)[:max_points]
        src_trans = src_trans[:, idx, :]
        Ns = max_points
    if Nt > max_points:
        idx = torch.randperm(Nt, device=target.device)[:max_points]
        target = target[:, idx, :]
        Nt = max_points

    d = torch.cdist(src_trans, target, p=2)  # [B, Ns, Nt]
    d_src = d.min(dim=2).values
    d_tgt = d.min(dim=1).values

    ks = max(1, int(d_src.shape[1] * keep_ratio))
    kt = max(1, int(d_tgt.shape[1] * keep_ratio))
    d_src = d_src.topk(ks, largest=False, dim=1).values
    d_tgt = d_tgt.topk(kt, largest=False, dim=1).values

    return (d_src.mean() + d_tgt.mean()) * 0.5


# ============================================================
# Dataset
# ============================================================

class JianduPoseDataset(Dataset):
    def __init__(self,
                 data_root: str,
                 split: str,
                 n_points: int = 1024,
                 categories: Optional[List[str]] = None,
                 random_sample: bool = True,
                 use_manifest: bool = True):
        self.data_root = Path(data_root)
        self.split = split
        self.n_points = n_points
        self.categories = None if categories is None or len(categories) == 0 else set(categories)
        self.random_sample = random_sample
        self.items = self._load_items(use_manifest=use_manifest)
        if len(self.items) == 0:
            raise RuntimeError(f"No samples found for split={split} under {self.data_root}")

    def _resolve_npz_path(self, rec: Dict) -> Optional[Path]:
        candidates = []
        if "npz" in rec:
            candidates.append(Path(rec["npz"]))
        if "relative_npz" in rec:
            rel = Path(rec["relative_npz"])
            # modelnet40_style.py stores relative_npz relative to OUTPUT_ROOT,
            # e.g. fracture/train/transverse/sample_xxx.npz
            candidates.append(self.data_root.parent / rel)
            # Also support relative path from current mode root.
            candidates.append(self.data_root / rel)
            if len(rel.parts) > 0 and rel.parts[0] == self.data_root.name:
                candidates.append(self.data_root / Path(*rel.parts[1:]))
        for p in candidates:
            if p.exists():
                return p
        return None

    def _load_items(self, use_manifest: bool) -> List[Path]:
        items: List[Path] = []
        manifest_path = self.data_root / f"{self.split}_manifest.json"
        if use_manifest and manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            for rec in manifest:
                cat = rec.get("category", None)
                if self.categories is not None and cat not in self.categories:
                    continue
                p = self._resolve_npz_path(rec)
                if p is not None:
                    items.append(p)
        else:
            split_dir = self.data_root / self.split
            if self.categories is None:
                glob_paths = sorted(split_dir.glob("*/*.npz")) + sorted(split_dir.glob("*.npz"))
            else:
                glob_paths = []
                for c in self.categories:
                    glob_paths.extend(sorted((split_dir / c).glob("*.npz")))
            items = glob_paths
        return items

    def __len__(self) -> int:
        return len(self.items)

    def _sample(self, pts: np.ndarray) -> np.ndarray:
        n = pts.shape[0]
        if n == self.n_points:
            return pts.astype(np.float32)
        replace = n < self.n_points
        if self.random_sample:
            idx = np.random.choice(n, self.n_points, replace=replace)
        else:
            if replace:
                idx = np.arange(self.n_points) % n
            else:
                # deterministic evenly spaced sampling
                idx = np.linspace(0, n - 1, self.n_points).astype(np.int64)
        return pts[idx].astype(np.float32)

    def __getitem__(self, idx: int) -> Dict:
        path = self.items[idx]
        data = np.load(path, allow_pickle=True)
        source = np.asarray(data["source"], dtype=np.float32)
        target = np.asarray(data["target"], dtype=np.float32)
        R_gt = np.asarray(data["R_gt"], dtype=np.float32)
        t_gt = np.asarray(data["t_gt"], dtype=np.float32).reshape(3)

        source = self._sample(source)
        target = self._sample(target)

        return {
            "source": torch.from_numpy(source),
            "target": torch.from_numpy(target),
            "R_gt": torch.from_numpy(R_gt),
            "t_gt": torch.from_numpy(t_gt),
            "path": str(path),
        }


def collate_fn(batch: List[Dict]) -> Dict:
    return {
        "source": torch.stack([b["source"] for b in batch], dim=0),
        "target": torch.stack([b["target"] for b in batch], dim=0),
        "R_gt": torch.stack([b["R_gt"] for b in batch], dim=0),
        "t_gt": torch.stack([b["t_gt"] for b in batch], dim=0),
        "path": [b["path"] for b in batch],
    }


# ============================================================
# Network blocks
# ============================================================

class SharedMLP(nn.Module):
    def __init__(self, channels: List[int], dropout: float = 0.0):
        super().__init__()
        layers = []
        for i in range(len(channels) - 1):
            layers.append(nn.Linear(channels[i], channels[i + 1]))
            if i != len(channels) - 2:
                layers.append(nn.BatchNorm1d(channels[i + 1]))
                layers.append(nn.ReLU(inplace=True))
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C]
        B, N, C = x.shape
        y = x.reshape(B * N, C)
        y = self.net(y)
        return y.reshape(B, N, -1)


class PointEncoder(nn.Module):
    def __init__(self, in_dim: int = 3, emb_dim: int = 256):
        super().__init__()
        self.mlp1 = SharedMLP([in_dim, 64, 128, emb_dim])
        self.mlp2 = SharedMLP([emb_dim * 2, emb_dim, emb_dim])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.mlp1(x)
        global_feat = local.max(dim=1, keepdim=True).values.expand(-1, x.shape[1], -1)
        feat = self.mlp2(torch.cat([local, global_feat], dim=-1))
        return feat


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.src_to_tgt = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.tgt_to_src = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_s1 = nn.LayerNorm(dim)
        self.norm_t1 = nn.LayerNorm(dim)
        self.ffn_s = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(inplace=True), nn.Linear(dim * 2, dim))
        self.ffn_t = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(inplace=True), nn.Linear(dim * 2, dim))
        self.norm_s2 = nn.LayerNorm(dim)
        self.norm_t2 = nn.LayerNorm(dim)

    def forward(self, src_feat: torch.Tensor, tgt_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s_msg, _ = self.src_to_tgt(src_feat, tgt_feat, tgt_feat, need_weights=False)
        t_msg, _ = self.tgt_to_src(tgt_feat, src_feat, src_feat, need_weights=False)
        src_feat = self.norm_s1(src_feat + s_msg)
        tgt_feat = self.norm_t1(tgt_feat + t_msg)
        src_feat = self.norm_s2(src_feat + self.ffn_s(src_feat))
        tgt_feat = self.norm_t2(tgt_feat + self.ffn_t(tgt_feat))
        return src_feat, tgt_feat


def local_distance_features(x: torch.Tensor, k: int = 16) -> torch.Tensor:
    """
    Rotation-invariant local scalar features:
      radius to centroid, mean/std/min/max kNN distance.
    x: [B, N, 3]
    return: [B, N, 5]
    """
    B, N, _ = x.shape
    center = x.mean(dim=1, keepdim=True)
    radius = torch.norm(x - center, dim=-1, keepdim=True)

    with torch.no_grad():
        # add big diagonal to avoid self as nearest neighbor
        d = torch.cdist(x, x, p=2)
        eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
        d = d.masked_fill(eye, 1e6)
        kk = min(k, max(1, N - 1))
        knn_d = d.topk(kk, largest=False, dim=-1).values
    mean_d = knn_d.mean(dim=-1, keepdim=True)
    std_d = knn_d.std(dim=-1, keepdim=True)
    min_d = knn_d.min(dim=-1, keepdim=True).values
    max_d = knn_d.max(dim=-1, keepdim=True).values
    return torch.cat([radius, mean_d, std_d, min_d, max_d], dim=-1)


# ============================================================
# Differentiable SVD pose head
# ============================================================

def weighted_procrustes(src: torch.Tensor,
                        tgt: torch.Tensor,
                        weights: Optional[torch.Tensor] = None,
                        eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Estimate R,t such that tgt ~= R @ src + t.
    src/tgt: [B, N, 3]
    weights: [B, N]

    重要：
    这个函数里面有 SVD / det。
    CUDA half 不支持 torch.linalg.svd 和 torch.det。
    所以即使外面开了 --amp，这里也必须强制关闭 autocast。
    """

    # 关键：整个 Procrustes 都关闭 AMP
    with torch.cuda.amp.autocast(enabled=False):
        B, N, _ = src.shape

        src_f = src.float()
        tgt_f = tgt.float()

        if weights is None:
            weights_f = torch.ones(B, N, device=src.device, dtype=torch.float32)
        else:
            weights_f = weights.float()

        weights_f = torch.clamp(weights_f, min=eps)
        weights_f = weights_f / (weights_f.sum(dim=1, keepdim=True) + eps)

        src_centroid = torch.sum(src_f * weights_f[:, :, None], dim=1, keepdim=True)
        tgt_centroid = torch.sum(tgt_f * weights_f[:, :, None], dim=1, keepdim=True)

        src_c = src_f - src_centroid
        tgt_c = tgt_f - tgt_centroid

        H = torch.bmm((src_c * weights_f[:, :, None]).transpose(1, 2), tgt_c)
        H = H.float()

        U, S, Vh = torch.linalg.svd(H, full_matrices=False)

        V = Vh.transpose(1, 2).float()
        Ut = U.transpose(1, 2).float()

        M = torch.bmm(V, Ut).float()
        det = torch.det(M).float()

        eye = torch.eye(3, device=src.device, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
        eye[:, 2, 2] = torch.where(
            det < 0,
            -torch.ones_like(det),
            torch.ones_like(det)
        )

        R = torch.bmm(torch.bmm(V, eye), Ut).float()
        t = tgt_centroid.squeeze(1) - torch.bmm(
            src_centroid,
            R.transpose(1, 2)
        ).squeeze(1)

        return R.float(), t.float()


class SoftCorrespondenceHead(nn.Module):
    """
    Stable pose-regression head for Jiandu fracture-face registration.

    重要：
    这里不再用 differentiable SVD / Procrustes。
    断裂面接近平面时，SVD backward 很容易 NaN。
    所以这里直接从 source/target 的全局特征回归 R,t。
    """
    def __init__(self, dim: int = 256, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

        # src mean/max feat + tgt mean/max feat + simple geometry stats
        in_dim = dim * 4 + 12

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.LayerNorm(512),

            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.LayerNorm(256),
        )

        self.out = nn.Linear(256, 9)

        # 初始化为接近 identity pose，训练开始更稳
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
        """
        6D rotation representation -> SO(3)
        x: [B, 6]
        return: [B, 3, 3]
        """
        a1 = x[:, 0:3]
        a2 = x[:, 3:6]

        b1 = F.normalize(a1, dim=1, eps=1e-6)
        b2 = a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=1, eps=1e-6)
        b3 = torch.cross(b1, b2, dim=1)

        R = torch.stack([b1, b2, b3], dim=2)
        return R

    def forward(self,
                src_xyz: torch.Tensor,
                tgt_xyz: torch.Tensor,
                src_feat: torch.Tensor,
                tgt_feat: torch.Tensor) -> Dict[str, torch.Tensor]:

        B = src_xyz.shape[0]

        src_feat = torch.nan_to_num(src_feat.float(), nan=0.0, posinf=1.0, neginf=-1.0)
        tgt_feat = torch.nan_to_num(tgt_feat.float(), nan=0.0, posinf=1.0, neginf=-1.0)
        src_xyz_f = torch.nan_to_num(src_xyz.float(), nan=0.0, posinf=1.0, neginf=-1.0)
        tgt_xyz_f = torch.nan_to_num(tgt_xyz.float(), nan=0.0, posinf=1.0, neginf=-1.0)

        src_mean_feat = src_feat.mean(dim=1)
        src_max_feat = src_feat.max(dim=1).values
        tgt_mean_feat = tgt_feat.mean(dim=1)
        tgt_max_feat = tgt_feat.max(dim=1).values

        src_center = src_xyz_f.mean(dim=1)
        tgt_center = tgt_xyz_f.mean(dim=1)
        src_std = src_xyz_f.std(dim=1)
        tgt_std = tgt_xyz_f.std(dim=1)

        geom = torch.cat(
            [
                src_center,
                tgt_center,
                tgt_center - src_center,
                tgt_std - src_std,
            ],
            dim=1
        )

        global_feat = torch.cat(
            [
                src_mean_feat,
                src_max_feat,
                tgt_mean_feat,
                tgt_max_feat,
                geom,
            ],
            dim=1
        )

        h = self.mlp(global_feat)
        delta = self.out(h)

        # identity-biased rotation
        base_rot6d = torch.tensor(
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            device=src_xyz.device,
            dtype=torch.float32
        ).view(1, 6).repeat(B, 1)

        rot6d = base_rot6d + 0.2 * delta[:, 0:6].float()
        R = self.rot6d_to_matrix(rot6d)

        # 平移先用中心差做初值，再让网络学 residual
        t_base = tgt_center - src_center
        t_res = 0.5 * torch.tanh(delta[:, 6:9].float())
        t = t_base + t_res

        R = torch.nan_to_num(R, nan=0.0, posinf=1.0, neginf=-1.0)
        t = torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0)

        weights = torch.ones(B, src_xyz.shape[1], device=src_xyz.device, dtype=torch.float32)

        return {
            "R": R.float(),
            "t": t.float(),
            "weights": weights,
        }


# ============================================================
# Sinkhorn for RPMNet-style matching
# ============================================================

def sinkhorn_log(score: torch.Tensor, n_iters: int = 5) -> torch.Tensor:
    # score: [B, N, M], returns approximately doubly stochastic matrix in normal domain.
    log_p = score
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=2, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True)
    return torch.exp(log_p)


# ============================================================
# Models
# ============================================================

class DCPModel(nn.Module):
    def __init__(self, emb_dim: int = 256, heads: int = 4, n_blocks: int = 2):
        super().__init__()
        self.encoder = PointEncoder(3, emb_dim)
        self.blocks = nn.ModuleList([CrossAttentionBlock(emb_dim, heads) for _ in range(n_blocks)])
        self.head = SoftCorrespondenceHead(emb_dim, temperature=0.07)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        sf = self.encoder(source)
        tf = self.encoder(target)
        for blk in self.blocks:
            sf, tf = blk(sf, tf)
        out = self.head(source, target, sf, tf)
        return out


class RPMNetModel(nn.Module):
    def __init__(self, emb_dim: int = 256, sinkhorn_iters: int = 5,
                 temp_init: float = 0.12, temp_min: float = 0.03, temp_decay: float = 0.97):
        super().__init__()
        self.encoder = PointEncoder(3, emb_dim)
        self.sinkhorn_iters = sinkhorn_iters
        self.temp_init = temp_init
        self.temp_min = temp_min
        self.temp_decay = temp_decay
        self.current_epoch = 0
        self.weight_head = nn.Sequential(nn.Linear(emb_dim, emb_dim // 2), nn.ReLU(inplace=True), nn.Linear(emb_dim // 2, 1), nn.Sigmoid())
        self.pose_head = SoftCorrespondenceHead(emb_dim, temperature=0.09)

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def temperature(self) -> float:
        return max(self.temp_min, self.temp_init * (self.temp_decay ** self.current_epoch))

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        sf = F.normalize(self.encoder(source), dim=-1)
        tf = F.normalize(self.encoder(target), dim=-1)
        temp = self.temperature()
        score = torch.bmm(sf, tf.transpose(1, 2)) / temp
        perm = sinkhorn_log(score, n_iters=self.sinkhorn_iters)
        # Row normalization for weighted target coordinates.
        row_sum = perm.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        prob = perm / row_sum
        out = self.pose_head(source, target, sf, tf)
        out["score"] = score
        out["prob"] = prob
        return out


class PRNetModel(nn.Module):
    def __init__(self, emb_dim: int = 256, heads: int = 4, n_iters: int = 3):
        super().__init__()
        self.n_iters = n_iters
        self.encoder = PointEncoder(3, emb_dim)
        self.block = CrossAttentionBlock(emb_dim, heads)
        self.head = SoftCorrespondenceHead(emb_dim, temperature=0.07)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = source.shape[0]
        R_total = torch.eye(3, device=source.device, dtype=source.dtype).unsqueeze(0).repeat(B, 1, 1)
        t_total = torch.zeros(B, 3, device=source.device, dtype=source.dtype)
        aux = []
        for _ in range(self.n_iters):
            src_aligned = transform_points(source, R_total, t_total)
            sf = self.encoder(src_aligned)
            tf = self.encoder(target)
            sf, tf = self.block(sf, tf)
            step = self.head(src_aligned, target, sf, tf)
            R_delta, t_delta = step["R"], step["t"]
            R_total, t_total = compose_transform(R_delta, t_delta, R_total, t_total)
            aux.append({"R": R_total, "t": t_total})
        return {"R": R_total, "t": t_total, "aux": aux}


class RIENetStyleModel(nn.Module):
    def __init__(self, emb_dim: int = 256, heads: int = 4, n_blocks: int = 2, k_geom: int = 16):
        super().__init__()
        self.k_geom = k_geom
        # coords + invariant local scalar geometry
        self.encoder = PointEncoder(3 + 5, emb_dim)
        self.blocks = nn.ModuleList([CrossAttentionBlock(emb_dim, heads) for _ in range(n_blocks)])
        self.head = SoftCorrespondenceHead(emb_dim, temperature=0.06)

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        sg = local_distance_features(source, k=self.k_geom)
        tg = local_distance_features(target, k=self.k_geom)
        sf = self.encoder(torch.cat([source, sg], dim=-1))
        tf = self.encoder(torch.cat([target, tg], dim=-1))
        for blk in self.blocks:
            sf, tf = blk(sf, tf)
        out = self.head(source, target, sf, tf)
        return out


def build_model(name: str, emb_dim: int, heads: int, n_blocks: int, prnet_iters: int, sinkhorn_iters: int) -> nn.Module:
    name = name.lower()
    if name == "dcp":
        return DCPModel(emb_dim=emb_dim, heads=heads, n_blocks=n_blocks)
    if name == "rpmnet":
        return RPMNetModel(emb_dim=emb_dim, sinkhorn_iters=sinkhorn_iters)
    if name == "prnet":
        return PRNetModel(emb_dim=emb_dim, heads=heads, n_iters=prnet_iters)
    if name == "rienet":
        return RIENetStyleModel(emb_dim=emb_dim, heads=heads, n_blocks=n_blocks)
    raise ValueError(f"Unknown model: {name}")


# ============================================================
# Loss, train, eval
# ============================================================

def compute_loss(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], args) -> Tuple[torch.Tensor, Dict[str, float]]:
    source = batch["source"]
    target = batch["target"]
    R_gt = batch["R_gt"]
    t_gt = batch["t_gt"]
    R_pred = pred["R"]
    t_pred = pred["t"]

    loss_R = rotation_geodesic_loss(R_pred, R_gt)
    loss_t = F.smooth_l1_loss(t_pred, t_gt)

    src_pred = transform_points(source, R_pred, t_pred)
    loss_align = trimmed_chamfer(src_pred, target, keep_ratio=args.trim_ratio, max_points=args.chamfer_points)

    loss = args.w_rot * loss_R + args.w_trans * loss_t + args.w_align * loss_align

    # Deep supervision for PRNet iterations.
    if "aux" in pred and args.w_aux > 0:
        aux_loss = 0.0
        for aux in pred["aux"][:-1]:
            aux_loss = aux_loss + rotation_geodesic_loss(aux["R"], R_gt) + F.smooth_l1_loss(aux["t"], t_gt)
        if len(pred["aux"]) > 1:
            aux_loss = aux_loss / (len(pred["aux"]) - 1)
            loss = loss + args.w_aux * aux_loss
    else:
        aux_loss = torch.tensor(0.0, device=source.device)

    with torch.no_grad():
        rre = rotation_geodesic_error_deg(R_pred, R_gt).mean()
        rte = torch.norm(t_pred - t_gt, dim=1).mean()
        rmse = rmse_to_gt_pose(source, R_pred, t_pred, R_gt, t_gt).mean()

    logs = {
        "loss": float(loss.detach().cpu()),
        "loss_R": float(loss_R.detach().cpu()),
        "loss_t": float(loss_t.detach().cpu()),
        "loss_align": float(loss_align.detach().cpu()),
        "loss_aux": float(aux_loss.detach().cpu()) if torch.is_tensor(aux_loss) else float(aux_loss),
        "R_error": float(rre.detach().cpu()),
        "t_error": float(rte.detach().cpu()),
        "rmse": float(rmse.detach().cpu()),
    }
    return loss, logs


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, args) -> Dict[str, float]:
    model.eval()
    all_loss, all_rre, all_rte, all_rmse = [], [], [], []
    recalls = []
    for batch in tqdm(loader, desc="Eval", leave=False):
        batch = to_device(batch, device)
        pred = model(batch["source"], batch["target"])
        loss, _ = compute_loss(pred, batch, args)
        R_pred, t_pred = pred["R"], pred["t"]
        R_gt, t_gt = batch["R_gt"], batch["t_gt"]
        rre = rotation_geodesic_error_deg(R_pred, R_gt)
        rte = torch.norm(t_pred - t_gt, dim=1)
        rmse = rmse_to_gt_pose(batch["source"], R_pred, t_pred, R_gt, t_gt)
        recall = ((rre <= args.rre_thresh) & (rte <= args.rte_thresh) & (rmse <= args.rmse_thresh)).float()

        all_loss.append(loss.detach().cpu())
        all_rre.append(rre.detach().cpu())
        all_rte.append(rte.detach().cpu())
        all_rmse.append(rmse.detach().cpu())
        recalls.append(recall.detach().cpu())

    loss = torch.stack(all_loss).mean().item()
    rre = torch.cat(all_rre).mean().item()
    rte = torch.cat(all_rte).mean().item()
    rmse = torch.cat(all_rmse).mean().item()
    recall = torch.cat(recalls).mean().item()
    return {
        "loss": loss,
        "R_error": rre,
        "t_error": rte,
        "rmse": rmse,
        "recall": recall,
    }


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, scaler, device: torch.device, args, epoch: int) -> Dict[str, float]:
    model.train()
    if hasattr(model, "set_epoch"):
        model.set_epoch(epoch)
    meters: Dict[str, List[float]] = {}
    pbar = tqdm(loader, desc=f"Train {epoch}", leave=False)
    for batch in pbar:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        if args.amp:
            with torch.cuda.amp.autocast():
                pred = model(batch["source"], batch["target"])
                loss, logs = compute_loss(pred, batch, args)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(batch["source"], batch["target"])
            loss, logs = compute_loss(pred, batch, args)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        for k, v in logs.items():
            meters.setdefault(k, []).append(v)
        pbar.set_postfix({
            "L": f"{np.mean(meters['loss']):.4f}",
            "R": f"{np.mean(meters['R_error']):.2f}",
            "t": f"{np.mean(meters['t_error']):.4f}",
        })

    return {k: float(np.mean(v)) for k, v in meters.items()}


def save_checkpoint(path: Path, model: nn.Module, optimizer, scheduler, epoch: int,
                    best_score: float, args, metrics: Dict[str, float]) -> None:
    ckpt = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "best_score": best_score,
        "args": vars(args),
        "metrics": metrics,
    }
    torch.save(ckpt, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="dcp", choices=["dcp", "rpmnet", "prnet", "rienet"])
    parser.add_argument("--data_root", type=str, required=True,
                        help="Extracted Jiandu_ModelNetStyle/fracture directory")
    parser.add_argument("--out_dir", type=str, default="./checkpoints_jiandu_pose")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_points", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--categories", type=str, default="",
                        help="Comma-separated categories, e.g. transverse,oblique. Empty means all.")

    # model size
    parser.add_argument("--emb_dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--n_blocks", type=int, default=2)
    parser.add_argument("--prnet_iters", type=int, default=3)
    parser.add_argument("--sinkhorn_iters", type=int, default=5)

    # loss weights
    parser.add_argument("--w_rot", type=float, default=2.0)
    parser.add_argument("--w_trans", type=float, default=10.0)
    parser.add_argument("--w_align", type=float, default=1.0)
    parser.add_argument("--w_aux", type=float, default=0.2)
    parser.add_argument("--trim_ratio", type=float, default=0.80)
    parser.add_argument("--chamfer_points", type=int, default=768)

    # metrics threshold. Because your npz is pair-normalized, t/rmse are normalized units.
    parser.add_argument("--rre_thresh", type=float, default=5.0)
    parser.add_argument("--rte_thresh", type=float, default=0.05)
    parser.add_argument("--rmse_thresh", type=float, default=0.05)

    # training stability
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--eval_only", action="store_true")

    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    print(f"[Data] {args.data_root}")
    print(f"[Model] {args.model}")

    out_dir = Path(args.out_dir) / args.model
    ensure_dir(out_dir)
    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    train_set = JianduPoseDataset(args.data_root, "train", n_points=args.n_points,
                                  categories=categories, random_sample=True)
    val_set = JianduPoseDataset(args.data_root, "val", n_points=args.n_points,
                                categories=categories, random_sample=False)
    test_set = JianduPoseDataset(args.data_root, "test", n_points=args.n_points,
                                 categories=categories, random_sample=False)
    print(f"[Dataset] train={len(train_set)} val={len(val_set)} test={len(test_set)}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, drop_last=False,
                            collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True, drop_last=False,
                             collate_fn=collate_fn)

    model = build_model(args.model, args.emb_dim, args.heads, args.n_blocks, args.prnet_iters, args.sinkhorn_iters)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    start_epoch = 1
    best_score = -1.0
    history = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
        if not args.eval_only:
            optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scheduler") is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[Resume] {args.resume}, start_epoch={start_epoch}, best_score={best_score:.4f}")

    if args.eval_only:
        val_metrics = evaluate(model, val_loader, device, args)
        test_metrics = evaluate(model, test_loader, device, args)
        print("[Val]", json.dumps(val_metrics, indent=2))
        print("[Test]", json.dumps(test_metrics, indent=2))
        return

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, device, args, epoch)
        val_metrics = evaluate(model, val_loader, device, args)
        scheduler.step()

        # Main score: recall first, then small error.
        score = val_metrics["recall"] - 0.01 * val_metrics["R_error"] - 0.1 * val_metrics["t_error"]
        is_best = score > best_score
        if is_best:
            best_score = score

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "val": val_metrics,
            "time_sec": time.time() - t0,
            "best": is_best,
        }
        history.append(row)
        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train L={train_metrics['loss']:.4f} R={train_metrics['R_error']:.3f} t={train_metrics['t_error']:.5f} rmse={train_metrics['rmse']:.5f} | "
            f"val L={val_metrics['loss']:.4f} R={val_metrics['R_error']:.3f} t={val_metrics['t_error']:.5f} rmse={val_metrics['rmse']:.5f} recall={val_metrics['recall']*100:.2f}% | "
            f"best={'YES' if is_best else 'no'}"
        )

        save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, epoch, best_score, args, val_metrics)
        if is_best:
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, epoch, best_score, args, val_metrics)

    print("\n[Final test with best checkpoint]")
    best_path = out_dir / "best.pt"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=True)
    test_metrics = evaluate(model, test_loader, device, args)
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)
    print("[Test]", json.dumps(test_metrics, indent=2))
    print(f"[Saved] {out_dir}")


if __name__ == "__main__":
    main()
