"""Directional metric weights, age residualization, and dual-view empirical ranks (Eqs. 6-8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from ckfs_hdf.data.encoding import field_balance_divisors

WeightMode = Literal["relative", "unnormalized", "unit"]
ViewMode = Literal["full", "no_svm_ranks", "no_age_adjusted_svm"]


@dataclass
class AgeResidualState:
    """Frozen OLS centered-age regression parameters estimated on training records."""

    age_channel_idx: int
    target_cols: np.ndarray
    age_mean: float
    target_means: np.ndarray
    slopes: np.ndarray
    residual_mean: np.ndarray
    residual_sd: np.ndarray


@dataclass
class RankTransformState:
    """Frozen sorted training references and rank standardization moments for one view."""

    refs: dict[int, np.ndarray]
    active_cols: np.ndarray
    rank_mean: np.ndarray
    rank_sd: np.ndarray
    value_divisors: np.ndarray
    rank_divisors: np.ndarray


@dataclass
class DualViewState:
    """Complete frozen dual-view value-and-rank representation state for selected panel I."""

    view_mode: ViewMode
    first_perm: np.ndarray
    second_perm: np.ndarray
    svm_owner: np.ndarray
    age_state: AgeResidualState | None
    unadjusted_rank_state: RankTransformState
    adjusted_rank_state: RankTransformState


def compute_class_relative_weights(
    selected_ids: Sequence[int],
    normalized_equal_scores: np.ndarray,
    *,
    amplitude: float = 0.25,
    mode: WeightMode = "relative",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute linear within-panel weights W_{cj} and mean-preserving V_{cj} (Eq. 6)."""
    if not (0.0 <= amplitude < 1.0):
        raise ValueError(f"Weight amplitude a must lie in [0, 1); got {amplitude}.")
    n_fields = normalized_equal_scores.shape[1]
    ids = np.sort(np.unique(np.asarray(selected_ids, dtype=int)))
    k = len(ids)

    w = np.zeros((3, n_fields), dtype=float)
    v = np.zeros((3, n_fields), dtype=float)
    if mode == "unit" or amplitude == 0.0 or k <= 1:
        w[:, ids] = 1.0
        v[:, ids] = 1.0
        return w, v

    ranks_zero_based = np.argsort(
        np.argsort(-normalized_equal_scores[:, ids], axis=1, kind="stable"),
        axis=1,
    )
    w[:, ids] = 1.0 + amplitude - (2.0 * amplitude * ranks_zero_based) / (k - 1)
    v[:, ids] = w[:, ids] / w[:, ids].mean(axis=0, keepdims=True)
    if mode == "unnormalized":
        return w, w.copy()
    if mode == "relative":
        return w, v
    raise ValueError(f"Unknown weight mode '{mode}'.")


def _fit_or_apply_age_residualization(
    x: np.ndarray,
    owner: np.ndarray,
    age_field_id: int | None,
    state: AgeResidualState | None,
    *,
    min_sd: float = 1e-12,
) -> tuple[np.ndarray, AgeResidualState | None]:
    if age_field_id is None:
        return x.copy(), None
    out = x.copy()
    if state is None:
        varying = np.array([col for col, vals in enumerate(x.T) if np.unique(vals).size > 2], dtype=int)
        age_cols = varying[owner[varying] == age_field_id]
        if len(age_cols) != 1:
            raise ValueError("Age residualization requires a single varying age channel with >2 distinct values.")
        age_col = int(age_cols[0])
        targets = varying[owner[varying] != age_field_id]
        age_mean = float(out[:, age_col].mean())
        centered_age = out[:, age_col] - age_mean
        denom = float(centered_age @ centered_age)
        target_means = out[:, targets].mean(axis=0)
        slopes = (centered_age @ (out[:, targets] - target_means)) / denom if len(targets) else np.empty(0)

        out[:, targets] -= target_means + centered_age[:, None] * slopes
        res_mean = out[:, targets].mean(axis=0) if len(targets) else np.empty(0)
        res_sd = out[:, targets].std(axis=0) if len(targets) else np.empty(0)
        if len(res_sd) and float(res_sd.min()) <= min_sd:
            raise ValueError(f"Fitted age-residual SD fell below {min_sd}.")
        if len(targets):
            out[:, targets] = (out[:, targets] - res_mean) / res_sd
        state = AgeResidualState(
            age_channel_idx=age_col,
            target_cols=targets,
            age_mean=age_mean,
            target_means=target_means,
            slopes=slopes,
            residual_mean=res_mean,
            residual_sd=res_sd,
        )
        return out, state

    if len(state.target_cols):
        centered_age = out[:, state.age_channel_idx] - state.age_mean
        out[:, state.target_cols] -= state.target_means + centered_age[:, None] * state.slopes
        out[:, state.target_cols] = (out[:, state.target_cols] - state.residual_mean) / state.residual_sd
    return out, state


def _fit_or_apply_rank_view(
    x_view: np.ndarray,
    owner: np.ndarray,
    first_perm: np.ndarray,
    state: RankTransformState | None,
) -> tuple[np.ndarray, np.ndarray, RankTransformState]:
    """Compute smoothed empirical ranks r(t) (Eq. 7) and interleave [values, ranks]/sqrt(2)."""
    rank_mat = x_view.copy()
    fitting = state is None
    if fitting:
        refs: dict[int, np.ndarray] = {}
        for col_idx, col_vals in enumerate(x_view.T):
            sorted_vals = np.sort(col_vals)
            if np.unique(sorted_vals).size > 2:
                refs[col_idx] = sorted_vals
        active_cols = np.array(list(refs.keys()), dtype=int)
        val_div = field_balance_divisors(x_view, owner)
    else:
        assert state is not None
        refs = state.refs
        active_cols = state.active_cols
        val_div = state.value_divisors

    for col_idx, ref_sorted in refs.items():
        vals = rank_mat[:, col_idx]
        left = np.searchsorted(ref_sorted, vals, side="left")
        right = np.searchsorted(ref_sorted, vals, side="right")
        # Mid-rank empirical CDF: (L(t) + E(t)/2 + 1/2) / (n + 1)
        rank_mat[:, col_idx] = (left + right + 1.0) / (2.0 * (len(ref_sorted) + 1.0))

    if fitting:
        if len(active_cols):
            r_mean = rank_mat[:, active_cols].mean(axis=0)
            r_sd = rank_mat[:, active_cols].std(axis=0)
            if float(r_sd.min()) <= 0.0:
                raise ValueError("Empirical rank channel exhibited zero training SD.")
            rank_mat[:, active_cols] = (rank_mat[:, active_cols] - r_mean) / r_sd
        else:
            r_mean = np.empty(0)
            r_sd = np.empty(0)
        rank_div = field_balance_divisors(rank_mat, owner)
        state = RankTransformState(
            refs=refs,
            active_cols=active_cols,
            rank_mean=r_mean,
            rank_sd=r_sd,
            value_divisors=val_div,
            rank_divisors=rank_div,
        )
    else:
        if len(active_cols):
            rank_mat[:, active_cols] = (rank_mat[:, active_cols] - state.rank_mean) / state.rank_sd
        rank_div = state.rank_divisors

    balanced_val = x_view / val_div
    balanced_rank = rank_mat / rank_div
    interleaved = np.hstack([balanced_val, balanced_rank])[:, first_perm] / np.sqrt(2.0)
    return balanced_val, interleaved, state


def fit_transform_dual_views(
    x_selected: np.ndarray,
    owner: np.ndarray,
    *,
    age_field_id: int | None = 1,
    view_mode: ViewMode = "full",
    min_age_residual_sd: float = 1e-12,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], DualViewState]:
    """Fit unadjusted and age-residualized value+rank blocks on training fold (Eq. 8)."""
    tiled_once = np.tile(owner, 2)
    first_perm = np.argsort(tiled_once, kind="stable")
    tiled_twice = np.tile(tiled_once[first_perm], 2)
    second_perm = np.argsort(tiled_twice, kind="stable")

    x_adj, age_state = _fit_or_apply_age_residualization(
        x_selected, owner, age_field_id, None, min_sd=min_age_residual_sd
    )
    b1, u0, raw_state = _fit_or_apply_rank_view(x_selected, owner, first_perm, None)
    b3, u1, adj_state = _fit_or_apply_rank_view(x_adj, owner, first_perm, None)

    if view_mode == "no_svm_ranks":
        svm_z = np.hstack([b1, b3])[:, first_perm] / np.sqrt(2.0)
        svm_owner = tiled_once[first_perm]
    elif view_mode == "no_age_adjusted_svm":
        svm_z = u0
        svm_owner = tiled_once[first_perm]
    elif view_mode == "full":
        svm_z = np.hstack([u0, u1])[:, second_perm] / np.sqrt(2.0)
        svm_owner = tiled_twice[second_perm]
    else:
        raise ValueError(f"Unknown view_mode '{view_mode}'.")

    state = DualViewState(
        view_mode=view_mode,
        first_perm=first_perm,
        second_perm=second_perm,
        svm_owner=svm_owner,
        age_state=age_state,
        unadjusted_rank_state=raw_state,
        adjusted_rank_state=adj_state,
    )
    return svm_z, (u0 / np.sqrt(2.0), u1 / np.sqrt(2.0)), state


def transform_dual_views(
    x_selected: np.ndarray,
    owner: np.ndarray,
    state: DualViewState,
    *,
    age_field_id: int | None = 1,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Transform new query records using strictly frozen training-fold view states."""
    x_adj, _ = _fit_or_apply_age_residualization(x_selected, owner, age_field_id, state.age_state)
    b1, u0, _ = _fit_or_apply_rank_view(x_selected, owner, state.first_perm, state.unadjusted_rank_state)
    b3, u1, _ = _fit_or_apply_rank_view(x_adj, owner, state.first_perm, state.adjusted_rank_state)

    if state.view_mode == "no_svm_ranks":
        svm_z = np.hstack([b1, b3])[:, state.first_perm] / np.sqrt(2.0)
    elif state.view_mode == "no_age_adjusted_svm":
        svm_z = u0
    else:
        svm_z = np.hstack([u0, u1])[:, state.second_perm] / np.sqrt(2.0)
    return svm_z, (u0 / np.sqrt(2.0), u1 / np.sqrt(2.0))
