"""Core mathematical operators and estimator for CKFS-HDF."""

from ckfs_hdf.core.classifier import CKFSHDFClassifier, CKFSHDFConfig
from ckfs_hdf.core.deletion import (
    DeletionScores,
    compute_whole_field_deletion_scores,
    select_shared_panel,
    verify_three_quarters_identity,
)
from ckfs_hdf.core.representation import (
    DualViewState,
    compute_class_relative_weights,
    fit_transform_dual_views,
    transform_dual_views,
)

__all__ = [
    "CKFSHDFClassifier",
    "CKFSHDFConfig",
    "DeletionScores",
    "DualViewState",
    "compute_class_relative_weights",
    "compute_whole_field_deletion_scores",
    "fit_transform_dual_views",
    "select_shared_panel",
    "transform_dual_views",
    "verify_three_quarters_identity",
]
