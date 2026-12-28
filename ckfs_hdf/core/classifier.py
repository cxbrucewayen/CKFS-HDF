"""CKFS-HDF estimator, RKHS-normalized OVR SVMs, and gated forest fusion (Eqs. 9-13, S6)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.special import xlogy
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC

from ckfs_hdf.core.deletion import (
    DeletionScores,
    SelectionRule,
    compute_whole_field_deletion_scores,
    select_shared_panel,
)
from ckfs_hdf.core.representation import (
    DualViewState,
    ViewMode,
    WeightMode,
    compute_class_relative_weights,
    fit_transform_dual_views,
    transform_dual_views,
)
from ckfs_hdf.data.encoding import MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema

FusionMode = Literal[
    "gated_entropy",     # Default CKFS-HDF (Eqs. 12-13)
    "svms_only",         # F01 right: SVMs alone
    "fixed_entropy",     # F02 right: agreement gate with constant entropy factor 1
    "ungated_entropy",   # F03 right / F04-F06 left: no agreement gate (A_ag = 1)
    "ungated_raw_only",  # F04 right: SVMs + unadjusted forest without gate
    "ungated_adj_only",  # F05 right: SVMs + age-adjusted forest without gate
    "forest_mean_only",  # F06 right: mean forest posterior alone
]


@dataclass(frozen=True)
class CKFSHDFConfig:
    """Complete configuration for CKFS-HDF and all 14 paired ablations."""

    budget_k: int = 32
    amplitude_a: float = 0.25
    penalty_multiplier_b: float = 1.0
    n_trees_l: int = 48
    selection_rule: SelectionRule = "equal"
    weight_mode: WeightMode = "relative"
    view_mode: ViewMode = "full"
    fusion_mode: FusionMode = "gated_entropy"
    svm_margin_factor: float = 2.0
    svm_tol: float = 1e-3
    seed_raw_forest: int = 3402
    seed_adj_forest: int = 3403
    split_seed: int = 355101
    fold_number: int = 1

    def with_updates(self, **kwargs: object) -> "CKFSHDFConfig":
        return replace(self, **kwargs)  # type: ignore[arg-type]


ABLATION_SPECS: dict[str, tuple[str, CKFSHDFConfig, CKFSHDFConfig]] = {
    "S01": ("Class-pair ranking", CKFSHDFConfig(), CKFSHDFConfig(selection_rule="pairwise")),
    "S02": ("Pool all negative records", CKFSHDFConfig(), CKFSHDFConfig(selection_rule="pooled_ovr")),
    "S03": ("No directional L2 scaling", CKFSHDFConfig(), CKFSHDFConfig(selection_rule="no_l2")),
    "S04": ("Seeded shuffle except age", CKFSHDFConfig(), CKFSHDFConfig(selection_rule="random_seeded")),
    "W01": ("No relative scaling", CKFSHDFConfig(), CKFSHDFConfig(weight_mode="unnormalized")),
    "W02": ("Unit distance weights", CKFSHDFConfig(), CKFSHDFConfig(weight_mode="unit")),
    "V01": ("No rank blocks in SVM", CKFSHDFConfig(), CKFSHDFConfig(view_mode="no_svm_ranks")),
    "V02": ("No age-adjusted blocks in SVM", CKFSHDFConfig(), CKFSHDFConfig(view_mode="no_age_adjusted_svm")),
    "F01": ("No forests", CKFSHDFConfig(), CKFSHDFConfig(fusion_mode="svms_only")),
    "F02": ("Constant entropy coefficient of 1", CKFSHDFConfig(), CKFSHDFConfig(fusion_mode="fixed_entropy")),
    "F03": ("No agreement gate", CKFSHDFConfig(), CKFSHDFConfig(fusion_mode="ungated_entropy")),
    "F04": (
        "Unadjusted forest only with SVM",
        CKFSHDFConfig(fusion_mode="ungated_entropy"),
        CKFSHDFConfig(fusion_mode="ungated_raw_only"),
    ),
    "F05": (
        "Age-adjusted forest only with SVM",
        CKFSHDFConfig(fusion_mode="ungated_entropy"),
        CKFSHDFConfig(fusion_mode="ungated_adj_only"),
    ),
    "F06": (
        "Forest mean alone",
        CKFSHDFConfig(fusion_mode="ungated_entropy"),
        CKFSHDFConfig(fusion_mode="forest_mean_only"),
    ),
}


def center_and_unit_normalize(scores: np.ndarray) -> np.ndarray:
    """Zero-sum unit-circle projection u(v) across 3 class components (Eq. 11)."""
    centered = scores - scores.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered, dtype=float), where=norms > 0)


def normalized_entropy_certainty(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Shannon entropy H(p) and clipped certainty clip(1 - H(p)/ln 3, 0, 1) (Eq. 12)."""
    entropy_vals = -xlogy(probs, probs).sum(axis=1)
    certainty = np.clip(1.0 - entropy_vals / np.log(3.0), 0.0, 1.0)
    return entropy_vals, certainty


def check_margin_preservation_bound(svm_margins: np.ndarray, q_weights: np.ndarray) -> np.ndarray:
    """Evaluate sufficient condition 2g > sqrt(2) q from Supplementary Eq. (S6)."""
    u_s = center_and_unit_normalize(svm_margins)
    sorted_u = np.sort(u_s, axis=1)
    gap = sorted_u[:, -1] - sorted_u[:, -2]
    return (2.0 * gap) > (np.sqrt(2.0) * q_weights)


@dataclass
class _PackedWeightedSVM:
    scale: np.ndarray
    gamma: float
    support_positions_in_union: np.ndarray
    model: SVC
    rkhs_norm: float


class CKFSHDFClassifier(BaseEstimator, ClassifierMixin):
    """Class-Aware Kernel Feature Selection with Heterogeneous Decision Fusion."""

    def __init__(
        self,
        config: CKFSHDFConfig = CKFSHDFConfig(),
        schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    ) -> None:
        self.config = config
        self.schema = schema

    def fit(self, train_df: pd.DataFrame, y: np.ndarray | None = None) -> "CKFSHDFClassifier":
        df = train_df.copy()
        if y is not None:
            df[self.schema.label_col] = np.asarray(y, dtype=int)

        t0 = perf_counter()
        self.encoder_ = MultiChannelFieldEncoder(self.schema)
        encoded = self.encoder_.fit_encode(df)
        t1 = perf_counter()

        self.deletion_scores_: DeletionScores = compute_whole_field_deletion_scores(
            encoded,
            excluded_indices=self.schema.excluded_indices,
        )
        self.selected_field_ids_: np.ndarray = select_shared_panel(
            self.deletion_scores_,
            budget_k=self.config.budget_k,
            rule=self.config.selection_rule,
            mandatory_indices=self.schema.mandatory_indices,
            excluded_indices=self.schema.excluded_indices,
            split_seed=self.config.split_seed,
            fold_number=self.config.fold_number,
        )
        t2 = perf_counter()

        x_sub, sub_owner = self.encoder_.transform_subset(df, self.selected_field_ids_)
        self.subset_owner_ = sub_owner
        self.linear_weights_, self.relative_weights_ = compute_class_relative_weights(
            self.selected_field_ids_,
            self.deletion_scores_.normalized_equal,
            amplitude=self.config.amplitude_a,
            mode=self.config.weight_mode,
        )

        svm_z, (tree_raw, tree_adj), self.view_state_ = fit_transform_dual_views(
            x_sub,
            sub_owner,
            age_field_id=self.schema.age_index,
            view_mode=self.config.view_mode,
        )
        self._fit_weighted_ovr_svms(svm_z, encoded.y)
        self._fit_view_forests(tree_raw, tree_adj, encoded.y)
        t3 = perf_counter()

        self.classes_ = np.arange(self.schema.n_classes, dtype=int)
        self.timing_ = {
            "encode_s": t1 - t0,
            "select_s": t2 - t1,
            "fit_s": t3 - t2,
            "train_s": t3 - t0,
        }
        return self

    def _fit_weighted_ovr_svms(self, svm_z: np.ndarray, y: np.ndarray) -> None:
        penalty_c = 2.0 * float(self.config.penalty_multiplier_b)
        raw_models: list[tuple[np.ndarray, float, SVC, float]] = []
        for c in range(3):
            scale = np.sqrt(self.relative_weights_[c, self.view_state_.svm_owner])
            z_weighted = np.ascontiguousarray(svm_z * scale)
            gamma_c = 1.0 / (z_weighted.shape[1] * float(z_weighted.var()))
            gram = squareform(np.exp(-gamma_c * pdist(z_weighted, "sqeuclidean")))
            np.fill_diagonal(gram, 1.0)
            clf = SVC(
                kernel="precomputed",
                C=penalty_c,
                class_weight="balanced",
                tol=self.config.svm_tol,
            ).fit(gram, (y == c).astype(int))
            dual = clf.dual_coef_[0]
            sv = clf.support_
            rkhs_norm = float(np.sqrt(dual @ gram[np.ix_(sv, sv)] @ dual))
            if rkhs_norm <= 0.0:
                raise RuntimeError(f"Nonpositive RKHS norm encountered for class {c}.")
            raw_models.append((scale, gamma_c, clf, rkhs_norm))

        union_sv = np.unique(np.concatenate([m[2].support_ for m in raw_models]))
        self.packed_support_rows_ = np.ascontiguousarray(svm_z[union_sv])
        self.svms_: list[_PackedWeightedSVM] = []
        for scale, gamma_c, clf, rkhs_norm in raw_models:
            pos = np.searchsorted(union_sv, clf.support_)
            self.svms_.append(_PackedWeightedSVM(scale, gamma_c, pos, clf, rkhs_norm))

    def _fit_view_forests(self, tree_raw: np.ndarray, tree_adj: np.ndarray, y: np.ndarray) -> None:
        common = dict(
            n_estimators=self.config.n_trees_l,
            criterion="gini",
            max_features="sqrt",
            min_samples_leaf=2,
            bootstrap=False,
            class_weight="balanced",
            n_jobs=1,
        )
        self.forest_raw_ = ExtraTreesClassifier(**common, random_state=self.config.seed_raw_forest).fit(tree_raw, y)
        self.forest_adj_ = ExtraTreesClassifier(**common, random_state=self.config.seed_adj_forest).fit(tree_adj, y)

    def _evaluate_branches(self, query_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        selected_names = [self.schema.field_names[int(j)] for j in np.sort(self.selected_field_ids_)]
        restricted_query = query_df[selected_names]
        x_sub, sub_owner = self.encoder_.transform_subset(restricted_query, self.selected_field_ids_)
        svm_z, (tree_raw, tree_adj) = transform_dual_views(
            x_sub,
            sub_owner,
            self.view_state_,
            age_field_id=self.schema.age_index,
        )

        margins = []
        for item in self.svms_:
            ref_sv = np.ascontiguousarray(self.packed_support_rows_[item.support_positions_in_union] * item.scale)
            k_eval = np.exp(-item.gamma * cdist(np.ascontiguousarray(svm_z * item.scale), ref_sv, "sqeuclidean"))
            full_k = np.zeros((len(query_df), item.model.shape_fit_[0]), dtype=float)
            full_k[:, item.model.support_] = k_eval
            margins.append(item.model.decision_function(full_k) / item.rkhs_norm)

        s_mat = np.column_stack(margins)
        p0 = self.forest_raw_.predict_proba(tree_raw)
        p1 = self.forest_adj_.predict_proba(tree_adj)
        return s_mat, p0, p1

    def fuse_scores(
        self,
        s_mat: np.ndarray,
        p0: np.ndarray,
        p1: np.ndarray,
        mode: FusionMode | None = None,
    ) -> dict[str, np.ndarray]:
        """Apply Eq. (11)-(13) or any fusion ablation F01-F06."""
        active_mode = self.config.fusion_mode if mode is None else mode
        u_s = center_and_unit_normalize(s_mat)
        p_mean = 0.5 * (p0 + p1)
        agree = (p0.argmax(axis=1) == p1.argmax(axis=1)).astype(float)
        entropy_vals, cert_mean = normalized_entropy_certainty(p_mean)

        if active_mode == "svms_only":
            combined = self.config.svm_margin_factor * u_s
            q = np.zeros(len(s_mat), dtype=float)
        elif active_mode == "forest_mean_only":
            combined = p_mean
            q = np.ones(len(s_mat), dtype=float)
        elif active_mode == "fixed_entropy":
            q = agree
            combined = self.config.svm_margin_factor * u_s + q[:, None] * center_and_unit_normalize(p_mean)
        elif active_mode == "ungated_entropy":
            q = cert_mean
            combined = self.config.svm_margin_factor * u_s + q[:, None] * center_and_unit_normalize(p_mean)
        elif active_mode == "ungated_raw_only":
            _, cert_raw = normalized_entropy_certainty(p0)
            q = cert_raw
            combined = self.config.svm_margin_factor * u_s + q[:, None] * center_and_unit_normalize(p0)
        elif active_mode == "ungated_adj_only":
            _, cert_adj = normalized_entropy_certainty(p1)
            q = cert_adj
            combined = self.config.svm_margin_factor * u_s + q[:, None] * center_and_unit_normalize(p1)
        elif active_mode == "gated_entropy":
            q = agree * cert_mean
            combined = self.config.svm_margin_factor * u_s + q[:, None] * center_and_unit_normalize(p_mean)
        else:
            raise ValueError(f"Unknown fusion mode '{active_mode}'.")

        return {
            "pred": combined.argmax(axis=1).astype(int),
            "combined_scores": combined,
            "svm_margins": s_mat,
            "p_raw": p0,
            "p_adj": p1,
            "p_mean": p_mean,
            "agreement": agree.astype(int),
            "entropy": entropy_vals,
            "certainty": cert_mean,
            "q_weight": q,
            "margin_bound_holds": check_margin_preservation_bound(s_mat, q),
        }

    def predict(self, query_df: pd.DataFrame) -> np.ndarray:
        s_mat, p0, p1 = self._evaluate_branches(query_df)
        return self.fuse_scores(s_mat, p0, p1)["pred"]

    def decision_diagnostics(self, query_df: pd.DataFrame) -> dict[str, np.ndarray]:
        s_mat, p0, p1 = self._evaluate_branches(query_df)
        return self.fuse_scores(s_mat, p0, p1)
