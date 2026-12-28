"""Single-pass fixed-bandwidth whole-field balanced kernel deletion (Eqs. 1-5).

Implements:
- Field-balanced selection matrix B_0 and fixed-bandwidth RBF kernel kappa (Eq. 1)
- Class-balanced opposing-mixture contrast vectors alpha_c (Eq. 2)
- Single-pass O(n^2 (D + P)) whole-field kernel deletion scores R_{cj} (Eq. 3)
- Row-wise L2 normalization S_c and shared ranking score G_j (Eq. 4)
- Pairwise MMD deletion scores R^{pair}_{ch,j} and exact 3/4 identity (Eq. 5)
- Selection ablations S01 (pairwise), S02 (pooled negatives), S03 (no L2), S04 (seeded random)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.spatial.distance import pdist

from ckfs_hdf.data.encoding import EncodedFold, field_balance_divisors

SelectionRule = Literal["equal", "pairwise", "pooled_ovr", "no_l2", "random_seeded"]
CLASS_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class DeletionScores:
    """Complete directional and pairwise whole-field deletion score matrices."""

    gamma_sel: float
    raw_equal: np.ndarray        # R_{cj}, shape (3, P)
    normalized_equal: np.ndarray # S_{cj}, shape (3, P)
    shared_score: np.ndarray     # G_j, shape (P,)
    raw_pooled_ovr: np.ndarray   # S02 raw scores, shape (3, P)
    raw_pairwise: np.ndarray     # R^{pair}_{ch,j}, shape (3, P) for pairs (0,1),(0,2),(1,2)


def row_l2_normalize(scores: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization mapping zero rows to zero vectors (Eq. 4)."""
    norms = np.linalg.norm(scores, axis=-1, keepdims=True)
    return np.divide(scores, norms, out=np.zeros_like(scores, dtype=float), where=norms > 0)


def build_balanced_selection_matrix(
    encoded: EncodedFold,
    excluded_indices: Sequence[int] = (0,),
) -> np.ndarray:
    """Construct B_0 by balancing nonconstant channels per field and zeroing excluded fields."""
    n_fields = len(encoded.field_names)
    div = field_balance_divisors(encoded.x, encoded.owner, n_fields=n_fields)
    b0 = encoded.x / div
    if excluded_indices:
        b0 = b0.copy()
        b0[:, np.isin(encoded.owner, np.asarray(excluded_indices, dtype=int))] = 0.0
    return b0


def build_contrast_vectors(y: np.ndarray, n_classes: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return balanced contrasts alpha_c (Eq. 2), pooled OVR contrasts, and pairwise contrasts."""
    if n_classes != 3:
        raise ValueError("CKFS-HDF three-class contrast operator requires n_classes == 3.")
    counts = np.bincount(y, minlength=3)
    if counts.min() <= 0:
        raise ValueError(f"Each class must have positive training count; got {counts.tolist()}.")

    mask = np.arange(3)[:, None] == y[None, :]
    pos = mask / counts[:, None]
    equal_contrasts = pos - 0.5 * (~mask) / counts[y][None, :]
    pooled_ovr = pos - (~mask) / (len(y) - counts[:, None])
    pairwise = np.stack([pos[c] - pos[h] for c, h in CLASS_PAIRS], axis=0)
    return equal_contrasts, pooled_ovr, pairwise


def compute_whole_field_deletion_scores(
    encoded: EncodedFold,
    excluded_indices: Sequence[int] = (0,),
    *,
    chunk_size: int = 8,
) -> DeletionScores:
    """Evaluate all P whole-field kernel deletions in a single pass at fixed bandwidth."""
    n_fields = len(encoded.field_names)
    b0 = build_balanced_selection_matrix(encoded, excluded_indices=excluded_indices)
    var_all = float(b0.var())
    if var_all <= 0.0:
        raise ValueError("Balanced selection matrix B_0 has zero global variance.")
    gamma_sel = 1.0 / (b0.shape[1] * var_all)

    sq_dist_full = pdist(b0, "sqeuclidean")
    upper_full = np.exp(-gamma_sel * sq_dist_full)

    equal_c, pooled_c, pair_c = build_contrast_vectors(encoded.y, n_classes=3)
    stacked_alphas = np.vstack([equal_c, pooled_c, pair_c])  # (9, n)

    tri_i, tri_k = np.triu_indices(len(b0), k=1)
    pair_weights = np.ascontiguousarray(stacked_alphas[:, tri_i] * stacked_alphas[:, tri_k])

    raw_all = np.empty((len(stacked_alphas), n_fields), dtype=float)
    buf = np.empty((min(chunk_size, n_fields), len(tri_i)), dtype=float)

    for start in range(0, n_fields, chunk_size):
        width = min(chunk_size, n_fields - start)
        piece = buf[:width]
        for offset in range(width):
            cols = np.ascontiguousarray(b0[:, encoded.owner == (start + offset)])
            if cols.shape[1] == 0:
                piece[offset].fill(0.0)
            else:
                pdist(cols, "sqeuclidean", out=piece[offset])
        # Compute upper-triangle entries of Delta_kappa_j = kappa - kappa_{-j}
        piece -= sq_dist_full
        piece *= gamma_sel
        np.exp(piece, out=piece)
        piece *= -1.0
        piece += upper_full
        # Strict upper-triangle sum equals (1/2) alpha^T Delta_kappa_j alpha since diagonal is 0.
        raw_all[:, start : start + width] = pair_weights @ piece.T

    raw_equal = raw_all[0:3]
    raw_pooled = raw_all[3:6]
    raw_pairwise = raw_all[6:9]
    norm_equal = row_l2_normalize(raw_equal)
    shared = norm_equal.mean(axis=0)

    return DeletionScores(
        gamma_sel=gamma_sel,
        raw_equal=raw_equal,
        normalized_equal=norm_equal,
        shared_score=shared,
        raw_pooled_ovr=raw_pooled,
        raw_pairwise=raw_pairwise,
    )


def verify_three_quarters_identity(scores: DeletionScores, atol: float = 1e-12) -> float:
    """Check Eq. (5): sum_c R_{cj} == (3/4) sum_{c<h} R^{pair}_{ch,j} across all fields."""
    lhs = scores.raw_equal.sum(axis=0)
    rhs = 0.75 * scores.raw_pairwise.sum(axis=0)
    max_err = float(np.max(np.abs(lhs - rhs)))
    if max_err > atol:
        raise AssertionError(f"Eq. (5) 3/4 identity violated: max error {max_err:.3e} > {atol:.3e}")
    return max_err


def select_shared_panel(
    scores: DeletionScores,
    *,
    budget_k: int = 32,
    rule: SelectionRule = "equal",
    mandatory_indices: Sequence[int] = (1,),
    excluded_indices: Sequence[int] = (0,),
    split_seed: int = 355101,
    fold_number: int = 1,
) -> np.ndarray:
    """Select ``budget_k`` original fields under the default rule or ablations S01-S04."""
    n_fields = scores.raw_equal.shape[1]
    mandatory = [int(i) for i in mandatory_indices]
    forbidden = set(int(i) for i in excluded_indices) | set(mandatory)
    candidates = np.array([j for j in range(n_fields) if j not in forbidden], dtype=int)
    slots = budget_k - len(mandatory)
    if slots < 0 or slots > len(candidates):
        raise ValueError(f"Invalid budget_k={budget_k} for {len(mandatory)} mandatory and {len(candidates)} candidate fields.")

    if rule == "random_seeded":
        rng_seed = 355140 + 5 * (int(split_seed) - 355101) + (int(fold_number) - 1)
        chosen = np.random.default_rng(rng_seed).permutation(candidates)[:slots]
        return np.asarray([*mandatory, *chosen.tolist()], dtype=int)

    if rule == "equal":
        agg = scores.shared_score
    elif rule == "pairwise":
        agg = row_l2_normalize(scores.raw_pairwise).mean(axis=0)
    elif rule == "pooled_ovr":
        agg = row_l2_normalize(scores.raw_pooled_ovr).mean(axis=0)
    elif rule == "no_l2":
        agg = scores.raw_equal.mean(axis=0)
    else:
        raise ValueError(f"Unknown selection rule '{rule}'.")

    # Stable descending sort ensures smaller original field indices win exact ties.
    ranking = np.argsort(-agg, kind="stable")
    chosen = [int(j) for j in ranking if int(j) not in forbidden][:slots]
    return np.asarray([*mandatory, *chosen], dtype=int)
