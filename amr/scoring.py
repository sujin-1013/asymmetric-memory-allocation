"""Grouped 1-NN retrieval with an asymmetric memory."""
from __future__ import annotations

import numpy as np

from .constants import GROUPS, R_SRC, TOP_K
from .memory import build_group_memory, l2_normalize


def group_view(x3: np.ndarray, group: tuple[int, int]) -> np.ndarray:
    """Concatenate the two component vectors of one group: (N, B, D) -> (N, 2D)."""
    lo, hi = group
    return np.concatenate([x3[:, lo, :], x3[:, hi, :]], axis=1).astype(np.float32)


def cos_1nn(query: np.ndarray, memory: np.ndarray) -> np.ndarray:
    d = 1.0 - l2_normalize(query) @ l2_normalize(memory).T
    return d.min(axis=1).astype(np.float32)


def score_machine(src3: np.ndarray, tgt3: np.ndarray, test3: np.ndarray,
                  r: float = R_SRC, top_k: int = TOP_K) -> np.ndarray:
    """Anomaly scores of the test clips of one machine type.

    Each group keeps a coreset of the source normals plus every target normal.
    The score is the mean of the ``top_k`` largest group-wise 1-NN cosine distances.
    """
    dists = []
    for g in GROUPS:
        memory = build_group_memory(group_view(src3, g), group_view(tgt3, g), r)
        dists.append(cos_1nn(group_view(test3, g), memory))
    d = np.stack(dists, axis=1)
    return np.sort(d, axis=1)[:, -top_k:].mean(axis=1).astype(np.float32)

