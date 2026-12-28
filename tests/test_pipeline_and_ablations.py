"""Unit tests for fold isolation, field-order invariance, and all 14 paired ablations."""

from __future__ import annotations

import numpy as np
import pytest

from ckfs_hdf.core.classifier import ABLATION_SPECS, CKFSHDFClassifier, CKFSHDFConfig
from ckfs_hdf.data.encoding import MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS
from ckfs_hdf.data.synthetic import make_synthetic_cohort
from ckfs_hdf.evaluation.cross_validation import run_ablation_suite


def test_query_prediction_ignores_unselected_fields_and_test_mutations() -> None:
    df = make_synthetic_cohort(n_samples=120, seed=505)
    train_df = df.iloc[:90].reset_index(drop=True)
    test_df = df.iloc[90:].drop(columns=["label", "group_id"]).reset_index(drop=True)

    clf = CKFSHDFClassifier(CKFSHDFConfig(budget_k=16, n_trees_l=16)).fit(train_df)
    pred_clean = clf.predict(test_df)

    # Corrupting unselected columns in test_df (or dropping them entirely) must not alter predictions.
    selected_names = {CANONICAL_68_FIELDS.field_names[int(i)] for i in clf.selected_field_ids_}
    mutated = test_df.copy()
    for col in mutated.columns:
        if col not in selected_names:
            mutated[col] = 999999.0 if col != "Sex" else "UNKNOWN_LEVEL"
    np.testing.assert_array_equal(pred_clean, clf.predict(mutated))
    np.testing.assert_array_equal(pred_clean, clf.predict(test_df[sorted(selected_names)]))

    # Single-record inference must match batch inference element-by-element (zero test-batch leakage).
    single_preds = np.array([clf.predict(test_df.iloc[[i]])[0] for i in range(5)], dtype=int)
    np.testing.assert_array_equal(pred_clean[:5], single_preds)


def test_encoder_restores_original_field_order_invariance() -> None:
    df = make_synthetic_cohort(n_samples=80, seed=606)
    enc = MultiChannelFieldEncoder(CANONICAL_68_FIELDS)
    enc.fit_encode(df.iloc[:60])

    ids_a = [32, 1, 14, 58, 54]
    ids_b = [1, 14, 32, 54, 58]
    xa, oa = enc.transform_subset(df.iloc[60:], ids_a)
    xb, ob = enc.transform_subset(df.iloc[60:], ids_b)
    np.testing.assert_array_equal(oa, ob)
    np.testing.assert_allclose(xa, xb, rtol=0.0, atol=0.0)


def test_all_14_paired_ablations_execute_cleanly() -> None:
    df = make_synthetic_cohort(n_samples=100, seed=707)
    assert len(ABLATION_SPECS) == 14
    summary = run_ablation_suite(
        df,
        CANONICAL_68_FIELDS,
        split_seeds=(355101,),
        n_splits=5,
        budget_k=16,
        n_bootstrap=200,
        n_exchange=500,
    )
    assert len(summary) == 14
    assert list(summary["id"]) == list(ABLATION_SPECS.keys())
    for row in summary.to_dict("records"):
        assert row["fixed"] + row["new_errors"] + row["switched_wrong"] == row["changed"]
        assert 0.0 < row["macro_f1_holm_p"] <= 1.0


def test_missing_selected_field_raises_key_error() -> None:
    df = make_synthetic_cohort(n_samples=80, seed=808)
    clf = CKFSHDFClassifier(CKFSHDFConfig(budget_k=12, n_trees_l=16)).fit(df.iloc[:60])
    incomplete_query = df.iloc[60:].drop(columns=["Age"])
    with pytest.raises(KeyError):
        clf.predict(incomplete_query)
