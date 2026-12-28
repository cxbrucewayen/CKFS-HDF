"""Unit tests verifying the exact algebraic identities of CKFS-HDF (Eqs. 5, 6, 9, S1-S6)."""

from __future__ import annotations

import numpy as np

from ckfs_hdf.core.classifier import center_and_unit_normalize, check_margin_preservation_bound
from ckfs_hdf.core.deletion import (
    compute_whole_field_deletion_scores,
    select_shared_panel,
    verify_three_quarters_identity,
)
from ckfs_hdf.core.representation import compute_class_relative_weights, fit_transform_dual_views
from ckfs_hdf.data.encoding import MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS
from ckfs_hdf.data.synthetic import make_synthetic_cohort
from ckfs_hdf.evaluation.metrics import compute_selection_stability


def test_eq5_three_quarters_pairwise_mmd_identity() -> None:
    df = make_synthetic_cohort(n_samples=96, seed=101)
    enc = MultiChannelFieldEncoder(CANONICAL_68_FIELDS).fit_encode(df)
    scores = compute_whole_field_deletion_scores(enc, excluded_indices=(0,))

    # Sex block (j=0) is zeroed in B_0, so its deletion score must vanish identically.
    np.testing.assert_allclose(scores.raw_equal[:, 0], 0.0, atol=1e-15)
    max_err = verify_three_quarters_identity(scores, atol=1e-12)
    assert max_err <= 1e-12

    # Unnormalized sums of equal-mixture and pairwise deletion must induce identical rankings.
    panel_no_l2 = select_shared_panel(scores, budget_k=24, rule="no_l2")
    raw_pair_rank = np.argsort(-scores.raw_pairwise.sum(axis=0), kind="stable")
    expected_pair = np.asarray([1, *[int(j) for j in raw_pair_rank if j not in {0, 1}][:23]], dtype=int)
    np.testing.assert_array_equal(panel_no_l2, expected_pair)


def test_eq6_and_eq9_mean_preserving_distance_weights() -> None:
    df = make_synthetic_cohort(n_samples=90, seed=202)
    enc = MultiChannelFieldEncoder(CANONICAL_68_FIELDS)
    tr_enc = enc.fit_encode(df)
    scores = compute_whole_field_deletion_scores(tr_enc)
    panel = select_shared_panel(scores, budget_k=32, rule="equal")

    w_lin, v_rel = compute_class_relative_weights(panel, scores.normalized_equal, amplitude=0.25)
    assert np.all(v_rel[:, panel] > 0.0)
    np.testing.assert_allclose(v_rel[:, panel].mean(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(w_lin[:, panel].mean(axis=1), 1.0, atol=1e-12)

    # Verify Eq. (S5): cross-class mean of weighted squared distances recovers unweighted squared distance.
    x_sub, sub_owner = enc.transform_subset(df, panel)
    svm_z, _, view_state = fit_transform_dual_views(x_sub, sub_owner, age_field_id=1)
    diff = svm_z[0] - svm_z[1]
    unweighted_sq = float(np.dot(diff, diff))
    weighted_sq = [
        float(np.sum(v_rel[c, view_state.svm_owner] * (diff**2)))
        for c in range(3)
    ]
    np.testing.assert_allclose(np.mean(weighted_sq), unweighted_sq, rtol=0.0, atol=1e-12)


def test_eq_s6_margin_preservation_bound() -> None:
    rng = np.random.default_rng(303)
    s_margins = rng.normal(size=(200, 3))
    p_probs = rng.dirichlet([1.2, 1.2, 1.2], size=200)
    q_weights = rng.uniform(0.0, 1.0, size=200)

    u_s = center_and_unit_normalize(s_margins)
    u_p = center_and_unit_normalize(p_probs)
    fused = 2.0 * u_s + q_weights[:, None] * u_p

    bound_holds = check_margin_preservation_bound(s_margins, q_weights)
    assert np.any(bound_holds)
    # Whenever 2g > sqrt(2) q holds, fused argmax MUST equal SVM argmax.
    np.testing.assert_array_equal(
        fused[bound_holds].argmax(axis=1),
        u_s[bound_holds].argmax(axis=1),
    )


def test_kuncheva_nogueira_constant_cardinality_equivalence() -> None:
    rng = np.random.default_rng(404)
    base = np.arange(2, 26)
    panels = [
        np.concatenate([[1], base, rng.choice(np.arange(26, 68), size=7, replace=False)])
        for _ in range(15)
    ]
    stab = compute_selection_stability(panels, n_total_fields=68)
    np.testing.assert_allclose(float(stab["kuncheva"]), float(stab["nogueira"]), atol=1e-12)
