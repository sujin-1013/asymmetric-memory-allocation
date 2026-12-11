"""Official DCASE 2025 Task 2 metric: Omega = harmonic mean of AUC_src, AUC_tgt, pAUC.

The per-domain AUC uses that domain's normal clips as negatives and ALL anomalous
clips of the machine type as positives. This reproduces the official evaluator's
"official score" exactly when computed from the same per-clip scores.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def parse_clip_name(name: str) -> tuple[int, str]:
    """(label, domain) from a DCASE 2025 test clip filename."""
    label = 1 if "anomaly" in name else 0
    domain = "source" if "source" in name else "target"
    return label, domain


def machine_metrics(scores: np.ndarray, labels: np.ndarray, domains: np.ndarray) -> dict:
    anom = labels == 1
    src_mask = ((domains == "source") & ~anom) | anom
    tgt_mask = ((domains == "target") & ~anom) | anom
    return {
        "auc_src": roc_auc_score(labels[src_mask], scores[src_mask]),
        "auc_tgt": roc_auc_score(labels[tgt_mask], scores[tgt_mask]),
        "pauc": roc_auc_score(labels, scores, max_fpr=0.1),
    }


def hmean(vals) -> float:
    vals = [max(v, 1e-9) for v in vals]
    return len(vals) / sum(1.0 / v for v in vals)


def omega(per_machine: list[dict]) -> float:
    """Official score: harmonic mean of all per-machine AUC_src/AUC_tgt/pAUC values."""
    vals = []
    for pm in per_machine:
        vals.extend([pm["auc_src"], pm["auc_tgt"], pm["pauc"]])
    return hmean(vals)


def machine_omega(pm: dict) -> float:
    return hmean([pm["auc_src"], pm["auc_tgt"], pm["pauc"]])
