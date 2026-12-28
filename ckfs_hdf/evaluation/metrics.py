"""Confusion-matrix metrics (Eq. S7), prediction transitions, and selection stability."""

from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np


def compute_confusion_metrics(confusion: np.ndarray) -> dict[str, float]:
    """Compute Macro F1, Accuracy, MCC, and classwise Precision/Recall/F1 from a 3x3 matrix."""
    mat = np.asarray(confusion, dtype=float)
    if mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 confusion matrix; got shape {mat.shape}.")
    row_sums = mat.sum(axis=1)
    col_sums = mat.sum(axis=0)
    if np.any(row_sums <= 0):
        raise ValueError("Every true class must have positive count in a pooled repeat.")

    tp = np.diag(mat)
    total = float(row_sums.sum())
    f1_per_class = (2.0 * tp) / (row_sums + col_sums)
    recall = tp / row_sums
    precision = np.divide(tp, col_sums, out=np.zeros_like(tp), where=col_sums > 0)
    specificity = (total - row_sums - col_sums + tp) / (total - row_sums)

    right = float(tp.sum())
    mcc_den = float(np.sqrt((total**2 - float((row_sums**2).sum())) * (total**2 - float((col_sums**2).sum()))))
    mcc = (total * right - float((row_sums * col_sums).sum())) / mcc_den if mcc_den > 0 else 0.0

    names = ("normal", "polyp", "cancer")
    out: dict[str, float] = {
        "macro_f1": float(f1_per_class.mean()),
        "accuracy": right / total,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_specificity": float(specificity.mean()),
        "mcc": float(mcc),
    }
    for idx, cls_name in enumerate(names):
        out[f"{cls_name}_precision"] = float(precision[idx])
        out[f"{cls_name}_recall"] = float(recall[idx])
        out[f"{cls_name}_f1"] = float(f1_per_class[idx])
    return out


def count_prediction_transitions(
    y_true: np.ndarray,
    group_ids: np.ndarray,
    pred_left: np.ndarray,
    pred_right: np.ndarray,
) -> dict[str, int]:
    """Decompose paired prediction changes from right (reference) to left (arm)."""
    y = np.asarray(y_true, dtype=int)
    left = np.asarray(pred_left, dtype=int)
    right = np.asarray(pred_right, dtype=int)
    if left.shape != right.shape or left.shape[-1] != len(y):
        raise ValueError("Paired prediction arrays must have shape (n_repeats, n_records).")

    y_b = y[None, :] if left.ndim == 2 else y
    changed = left != right
    fixed = (left == y_b) & changed
    added = (right == y_b) & changed
    switched = changed & ~fixed & ~added

    per_record_changed = changed.any(axis=0) if changed.ndim == 2 else changed
    affected_groups = np.unique(np.asarray(group_ids)[per_record_changed])

    return {
        "opportunities": int(left.size),
        "changed_records": int(per_record_changed.sum()),
        "changed_groups": int(len(affected_groups)),
        "changed": int(changed.sum()),
        "fixed": int(fixed.sum()),
        "new_errors": int(added.sum()),
        "switched_wrong": int(switched.sum()),
        "net_correct": int(fixed.sum() - added.sum()),
    }


def compute_selection_stability(
    panels: Sequence[Sequence[int]],
    n_total_fields: int = 68,
) -> dict[str, float | int]:
    """Compute Jaccard, Kuncheva (2007), and Nogueira et al. (2018) stability across M folds."""
    m_folds = len(panels)
    if m_folds < 2:
        raise ValueError("At least two panels are required to evaluate selection stability.")
    sets = [frozenset(int(i) for i in p) for p in panels]
    sizes = [len(s) for s in sets]
    k_const = sizes[0]

    intersections = []
    jaccards = []
    kunchevas = []
    for s_a, s_b in combinations(sets, 2):
        inter = len(s_a & s_b)
        union = len(s_a | s_b)
        intersections.append(inter)
        jaccards.append(inter / float(union) if union > 0 else 1.0)
        if len(s_a) == len(s_b) == k_const and 0 < k_const < n_total_fields:
            denom = k_const - (k_const**2) / float(n_total_fields)
            kunchevas.append((inter - (k_const**2) / float(n_total_fields)) / denom)

    # Binary selection matrix Z of shape (M, P) for Nogueira et al. (2018) estimator
    z_mat = np.zeros((m_folds, n_total_fields), dtype=float)
    for row_idx, s in enumerate(sets):
        for fid in s:
            z_mat[row_idx, fid] = 1.0
    p_hat = z_mat.mean(axis=0)
    s_var = (m_folds / float(m_folds - 1)) * p_hat * (1.0 - p_hat)
    k_bar = float(z_mat.sum(axis=1).mean())
    nog_denom = (k_bar / float(n_total_fields)) * (1.0 - k_bar / float(n_total_fields))
    nogueira = float(1.0 - s_var.mean() / nog_denom) if nog_denom > 0 else 1.0

    ever_selected = int((z_mat.sum(axis=0) > 0).sum())
    always_selected = int((z_mat.sum(axis=0) == m_folds).sum())

    return {
        "n_folds": m_folds,
        "distinct_sets": len(set(sets)),
        "ever_selected": ever_selected,
        "always_selected": always_selected,
        "mean_intersection": float(np.mean(intersections)),
        "min_intersection": int(np.min(intersections)),
        "max_intersection": int(np.max(intersections)),
        "jaccard": float(np.mean(jaccards)),
        "kuncheva": float(np.mean(kunchevas)) if kunchevas else float("nan"),
        "nogueira": nogueira,
    }
