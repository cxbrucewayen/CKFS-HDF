"""Unit tests for classical & neural baseline selectors, profile linking, and group inference."""

from __future__ import annotations

import numpy as np
import pytest

from ckfs_hdf.baselines.classical import (
    select_mrmr_mid,
    select_sfs,
    select_siofs,
    select_stabl,
    select_svm_rfe,
)
from ckfs_hdf.baselines.common import evaluate_diagnostic_controls
from ckfs_hdf.data.cleaning import align_wbc_differential_counts, link_matching_profiles
from ckfs_hdf.data.encoding import MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS
from ckfs_hdf.data.synthetic import make_synthetic_cohort
from ckfs_hdf.evaluation.inference import holm_adjust, paired_group_inference


def test_profile_matching_links_exact_and_panel_duplicates() -> None:
    df = make_synthetic_cohort(n_samples=40, seed=909)
    df_dup = df.copy()
    # Create an exact duplicate of record 0 at record 5
    for col in CANONICAL_68_FIELDS.field_names:
        df_dup.at[5, col] = df_dup.at[0, col]
    aligned = align_wbc_differential_counts(df_dup)
    groups = link_matching_profiles(aligned, CANONICAL_68_FIELDS)
    assert groups[0] == groups[5]


def test_classical_selectors_and_diagnostic_controls() -> None:
    df = make_synthetic_cohort(n_samples=75, seed=1010)
    tr, te = df.iloc[:55].reset_index(drop=True), df.iloc[55:].reset_index(drop=True)
    enc = MultiChannelFieldEncoder(CANONICAL_68_FIELDS)
    tr_enc = enc.fit_encode(tr)

    k = 10
    mrmr_ids = select_mrmr_mid(tr, CANONICAL_68_FIELDS, budget_k=k)
    rfe_ids = select_svm_rfe(tr_enc, budget_k=k)
    sfs_ids = select_sfs(tr, CANONICAL_68_FIELDS, budget_k=4, inner_splits=3)
    stabl_ids = select_stabl(tr_enc, budget_k=k, n_bootstraps=8, n_penalties=4)
    siofs_ids = select_siofs(tr_enc, budget_k=k)

    for chosen, target in [(mrmr_ids, k), (rfe_ids, k), (sfs_ids, 4), (stabl_ids, k), (siofs_ids, k)]:
        assert len(chosen) == len(set(chosen.tolist())) == target

    diags = evaluate_diagnostic_controls(tr, te[list(CANONICAL_68_FIELDS.field_names)], mrmr_ids, CANONICAL_68_FIELDS)
    assert {"All68", "No_sex_67", "CKFS32_common_SVC", "Missing_only", "No_sex_without_stool_CEA"}.issubset(diags)
    for pred in diags.values():
        assert pred.shape == (len(te),)
        assert np.isin(pred, [0, 1, 2]).all()


def test_neural_selectors_when_torch_available() -> None:
    torch = pytest.importorskip("torch")
    assert torch is not None
    from ckfs_hdf.baselines.neural import (
        select_gradenfs,
        select_lassonet,
        select_sand,
        select_skinny_trees,
        select_stg,
    )

    df = make_synthetic_cohort(n_samples=60, seed=1111)
    tr_enc = MultiChannelFieldEncoder(CANONICAL_68_FIELDS).fit_encode(df)
    k = 8
    assert len(set(select_lassonet(tr_enc, budget_k=k, dense_epochs=10, max_levels=12, path_epochs=2).tolist())) == k
    assert len(set(select_stg(tr_enc, budget_k=k, epochs=12).tolist())) == k
    assert len(set(select_sand(tr_enc, budget_k=k, epochs=12).tolist())) == k
    assert len(set(select_skinny_trees(tr_enc, budget_k=k, epochs=12).tolist())) == k
    assert len(set(select_gradenfs(tr_enc, budget_k=k, epochs=10, hidden_width=32).tolist())) == k


def test_group_bootstrap_and_exchange_inference() -> None:
    rng = np.random.default_rng(1212)
    y = np.repeat([0, 1, 2], 30)
    groups = np.repeat(np.arange(45), 2)
    # Left predictions substantially more accurate than right predictions
    pred_left = y.copy()[None, :].repeat(3, axis=0)
    flip_l = rng.random(pred_left.shape) < 0.05
    pred_left[flip_l] = (pred_left[flip_l] + 1) % 3

    pred_right = y.copy()[None, :].repeat(3, axis=0)
    flip_r = rng.random(pred_right.shape) < 0.28
    pred_right[flip_r] = (pred_right[flip_r] + 1) % 3

    stats = paired_group_inference(y, groups, pred_left, pred_right, n_bootstrap=1000, n_exchange=4000)
    assert stats["delta_macro_f1_pp"] > 10.0
    assert stats["macro_f1_lo95_pp"] > 0.0
    assert stats["macro_f1_p"] < 0.01

    adjusted = holm_adjust([0.001, 0.02, 0.04, 0.50])
    np.testing.assert_allclose(adjusted, [0.004, 0.06, 0.08, 0.50])
