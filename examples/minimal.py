"""Minimal executable API demonstration for CKFS-HDF on synthetic multi-channel data."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from ckfs_hdf import CKFSHDFClassifier, CKFSHDFConfig, make_synthetic_cohort
from ckfs_hdf.core.deletion import verify_three_quarters_identity
from ckfs_hdf.evaluation.metrics import compute_confusion_metrics


def main() -> None:
    df = make_synthetic_cohort(n_samples=180, seed=202601)
    train_df = df.iloc[:135].reset_index(drop=True)
    test_df = df.iloc[135:].reset_index(drop=True)

    clf = CKFSHDFClassifier(CKFSHDFConfig(budget_k=32, amplitude_a=0.25, n_trees_l=48))
    clf.fit(train_df)

    # Verify exact mathematical identities on the fitted training fold
    id_err = verify_three_quarters_identity(clf.deletion_scores_)
    mean_weights = clf.relative_weights_[:, clf.selected_field_ids_].mean(axis=0)
    assert np.allclose(mean_weights, 1.0, atol=1e-12)

    diag = clf.decision_diagnostics(test_df.drop(columns=["label", "group_id"]))
    cm = np.bincount(3 * test_df["label"].to_numpy(int) + diag["pred"], minlength=9).reshape(3, 3)
    metrics = compute_confusion_metrics(cm)

    print(f"Selected shared panel size: {len(clf.selected_field_ids_)} fields (mandatory Age included: {1 in clf.selected_field_ids_}, Sex excluded: {0 not in clf.selected_field_ids_})")
    print(f"Eq. (5) 3/4 pairwise MMD identity max error: {id_err:.3e}")
    print(f"Eq. (6) cross-class mean weight deviation:   {np.max(np.abs(mean_weights - 1.0)):.3e}")
    print(f"Synthetic holdout Macro F1: {metrics['macro_f1']:.4f} | Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
