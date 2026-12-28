"""Group-level multinomial bootstrap CIs, sparse group-exchange randomization, and Holm control."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix


def holm_adjust(raw_p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm (1979) multiplicity adjustment preserving input shape."""
    p = np.asarray(raw_p_values, dtype=float)
    flat = p.ravel()
    order = np.argsort(flat, kind="stable")
    adjusted = np.empty_like(flat)
    multipliers = np.arange(flat.size, 0, -1, dtype=float)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(flat[order] * multipliers))
    return adjusted.reshape(p.shape)


def build_group_confusion_tensor(
    y_true: np.ndarray,
    group_ids: np.ndarray,
    predictions: np.ndarray,
) -> np.ndarray:
    """Aggregate predictions of shape (R, N) into group confusion tensor (G, R, 3, 3)."""
    y = np.asarray(y_true, dtype=int)
    _, compact_groups = np.unique(np.asarray(group_ids), return_inverse=True)
    n_groups = int(compact_groups.max()) + 1
    preds = np.asarray(predictions, dtype=int)
    if preds.ndim == 1:
        preds = preds[None, :]

    rows = np.stack(
        [np.bincount(9 * compact_groups + 3 * y + p_rep, minlength=n_groups * 9) for p_rep in preds],
        axis=0,
    )
    return rows.reshape(len(preds), n_groups, 3, 3).transpose(1, 0, 2, 3)


def _score_primary_stack(confusions: np.ndarray) -> np.ndarray:
    """Evaluate [macro_f1, accuracy] across arbitrary leading batch dimensions of (..., 3, 3)."""
    mat = np.asarray(confusions, dtype=np.float64)
    actual = mat.sum(axis=-1)
    predicted = mat.sum(axis=-2)
    if not np.all(actual > 0):
        raise ValueError("A true class was absent in a resampled confusion matrix.")
    tp = mat.diagonal(axis1=-2, axis2=-1)
    f1 = (2.0 * tp) / (actual + predicted)
    acc = tp.sum(axis=-1) / actual.sum(axis=-1)
    return np.stack([f1.mean(axis=-1), acc], axis=-1)


def group_bootstrap_intervals(
    left_group_cm: np.ndarray,
    right_group_cm: np.ndarray,
    *,
    n_draws: int = 10_000,
    seed: int = 355131,
) -> dict[str, tuple[float, float]]:
    """Pointwise 95% group-level multinomial bootstrap bounds in percentage points."""
    n_groups, n_repeats, _, _ = left_group_cm.shape
    rng = np.random.default_rng(seed)
    chunk = min(400, n_draws)
    draws_done = 0
    weights_blocks = []
    while draws_done < n_draws:
        step = min(chunk, n_draws - draws_done)
        weights_blocks.append(rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=step))
        draws_done += step
    weights = np.concatenate(weights_blocks, axis=0).astype(np.float64)

    left_boot = (weights @ left_group_cm.reshape(n_groups, -1)).reshape(n_draws, n_repeats, 3, 3)
    right_boot = (weights @ right_group_cm.reshape(n_groups, -1)).reshape(n_draws, n_repeats, 3, 3)
    diffs_pp = 100.0 * (_score_primary_stack(left_boot).mean(axis=1) - _score_primary_stack(right_boot).mean(axis=1))
    bounds = np.quantile(diffs_pp, [0.025, 0.975], axis=0, method="linear")
    return {
        "macro_f1_ci95_pp": (float(bounds[0, 0]), float(bounds[1, 0])),
        "accuracy_ci95_pp": (float(bounds[0, 1]), float(bounds[1, 1])),
    }


def group_exchange_randomization(
    pair_tensors: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    n_draws: int = 1_000_000,
    seed: int = 355132,
    tie_tol_pp: float = 1e-10,
    block_size: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse sufficient-statistic group-synchronized label-exchange test across all pairs."""
    n_pairs = len(pair_tensors)
    left = np.stack([p[0] for p in pair_tensors], axis=0)
    right = np.stack([p[1] for p in pair_tensors], axis=0)
    _, n_groups, n_repeats, _, _ = left.shape
    n_records = int(left[0, :, 0].sum())

    observed_pp = 100.0 * (
        _score_primary_stack(left.sum(axis=1)).mean(axis=1)
        - _score_primary_stack(right.sum(axis=1)).mean(axis=1)
    )
    ntrue = left.sum(axis=(1, 4))

    def sufficient(tensor: np.ndarray) -> np.ndarray:
        tp = tensor.diagonal(axis1=-2, axis2=-1)
        pred_pos = tensor.sum(axis=-2)
        return np.stack([tp, pred_pos], axis=0).transpose(0, 1, 3, 4, 2).reshape(2, -1, n_groups)

    a_mat = sufficient(left)
    b_mat = sufficient(right)
    changed_mask = np.any(a_mat != b_mat, axis=(0, 2))
    pair_ids = np.flatnonzero(changed_mask) // (n_repeats * 3)
    active_pairs, starts = np.unique(pair_ids, return_index=True)

    diffs_sparse = csr_matrix((a_mat[:, changed_mask] - b_mat[:, changed_mask]).reshape(-1, n_groups).astype(np.int16))
    tp_l, p_l = a_mat[:, changed_mask].sum(axis=-1)
    tp_r, p_r = b_mat[:, changed_mask].sum(axis=-1)
    truth_flat = ntrue.ravel()[changed_mask]
    tl, tr = tp_l[:, None], tp_r[:, None]
    dl, dr = (truth_flat + p_l)[:, None], (truth_flat + p_r)[:, None]
    net_correct = np.rint(observed_pp[:, 1] * n_repeats * n_records / 100.0).astype(int)

    extremes = np.zeros((n_pairs, 2), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for offset in range(0, n_draws, block_size):
        cur = min(block_size, n_draws - offset)
        coins = np.ascontiguousarray(rng.integers(0, 2, size=(cur, n_groups), dtype=np.int64).T, dtype=np.int16)
        sim_pp = np.zeros((n_pairs, 2, cur), dtype=float)
        if len(active_pairs):
            h_delta, p_delta = (diffs_sparse @ coins).reshape(2, -1, cur)
            f1_cells = (tl - h_delta) / (dl - p_delta) - (tr + h_delta) / (dr + p_delta)
            f1_sum = np.add.reduceat(f1_cells, starts, axis=0)
            sim_pp[active_pairs, 0] = (200.0 / (n_repeats * 3.0)) * f1_sum
            net_sim = net_correct[active_pairs, None] - 2 * np.add.reduceat(h_delta, starts, axis=0)
            sim_pp[active_pairs, 1] = (100.0 / (n_repeats * float(n_records))) * net_sim
        extremes += (np.abs(sim_pp) >= (np.abs(observed_pp[..., None]) - tie_tol_pp)).sum(axis=-1)

    raw_p = (1.0 + extremes.astype(float)) / (1.0 + float(n_draws))
    return observed_pp, extremes, raw_p


def paired_group_inference(
    y_true: np.ndarray,
    group_ids: np.ndarray,
    pred_left: np.ndarray,
    pred_right: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    n_exchange: int = 10_000,
    bootstrap_seed: int = 355131,
    exchange_seed: int = 355132,
) -> dict[str, float]:
    """Convenience single-pair bootstrap + exchange inference wrapper."""
    left_cm = build_group_confusion_tensor(y_true, group_ids, pred_left)
    right_cm = build_group_confusion_tensor(y_true, group_ids, pred_right)
    ci = group_bootstrap_intervals(left_group_cm=left_cm, right_group_cm=right_cm, n_draws=n_bootstrap, seed=bootstrap_seed)
    obs, ext, raw_p = group_exchange_randomization(
        [(left_cm, right_cm)], n_draws=n_exchange, seed=exchange_seed
    )
    return {
        "delta_macro_f1_pp": float(obs[0, 0]),
        "macro_f1_lo95_pp": ci["macro_f1_ci95_pp"][0],
        "macro_f1_hi95_pp": ci["macro_f1_ci95_pp"][1],
        "macro_f1_p": float(raw_p[0, 0]),
        "macro_f1_extremes": int(ext[0, 0]),
        "delta_accuracy_pp": float(obs[0, 1]),
        "accuracy_lo95_pp": ci["accuracy_ci95_pp"][0],
        "accuracy_hi95_pp": ci["accuracy_ci95_pp"][1],
        "accuracy_p": float(raw_p[0, 1]),
        "accuracy_extremes": int(ext[0, 1]),
    }
