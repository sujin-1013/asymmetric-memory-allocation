"""Asymmetric memory: greedy farthest-point coreset of the source normals, all target normals kept."""
from __future__ import annotations

import numpy as np

from .constants import EPS


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + EPS)


def nearest_to_target_index(src: np.ndarray, tgt: np.ndarray) -> int:
    """Index of the source vector closest (cosine) to any target vector."""
    d = 1.0 - l2_normalize(src) @ l2_normalize(tgt).T
    return int(d.min(axis=1).argmin())


def greedy_farthest_point(src: np.ndarray, keep: int, init_idx: int) -> np.ndarray:
    """Greedy farthest-point (k-center greedy) selection under cosine distance."""
    x = l2_normalize(src)
    selected = [init_idx]
    d_min = 1.0 - x @ x[init_idx]
    for _ in range(keep - 1):
        idx = int(d_min.argmax())
        selected.append(idx)
        d_min = np.minimum(d_min, 1.0 - x @ x[idx])
    return np.asarray(selected, dtype=np.int64)


def build_group_memory(src_g: np.ndarray, tgt_g: np.ndarray, r: float) -> np.ndarray:
    """Source coreset (budget round(r * n_src), anchored at the target) plus all target vectors."""
    keep = max(1, int(round(r * len(src_g))))
    if keep < len(src_g):
        idx = greedy_farthest_point(src_g, keep, nearest_to_target_index(src_g, tgt_g))
        src_g = src_g[idx]
    return np.concatenate([src_g, tgt_g], axis=0).astype(np.float32)
