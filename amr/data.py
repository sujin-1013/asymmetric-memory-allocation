"""Feature caches and labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .metrics import parse_clip_name


def load_features(cache_dir: Path, split: str, machine: str, subset: str):
    """Time-max-pooled features (N, B, D) and clip file names of one cache entry."""
    stem = f"{split}_{machine}_{subset}"
    files = [Path(x).name for x in (cache_dir / "file_lists" / f"{stem}_files.txt")
             .read_text().split("\n") if x.strip()]
    with np.load(cache_dir / f"{stem}_pooled.npz") as z:
        return z["max"].astype(np.float32), files


def split_source_target(train3: np.ndarray, files: list[str]):
    is_src = np.asarray(["source" in f for f in files])
    return train3[is_src], train3[~is_src]


def load_eval_truth(eval_list_csv: Path) -> dict:
    """(machine, anonymized name) -> true name, from the official ``eval_data_list_2025.csv``."""
    truth, machine = {}, None
    for line in eval_list_csv.read_text().split("\n"):
        line = line.strip()
        if not line:
            continue
        if "," not in line:
            machine = line
            continue
        anon, true_name = line.split(",")[:2]
        truth[(machine, anon)] = true_name
    return truth


def test_labels(split: str, machine: str, files: list[str], truth: dict | None):
    """(labels, domains) of the test clips of one machine type."""
    if split == "eval":
        if truth is None:
            raise ValueError("the eval split needs --eval-list (official ground truth)")
        files = [truth[(machine, f)] for f in files]
    labels, domains = zip(*[parse_clip_name(f) for f in files])
    return np.asarray(labels), np.asarray(domains)
