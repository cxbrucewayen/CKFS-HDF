"""Whole-field adaptations of ten representative feature selectors and common comparator."""

from ckfs_hdf.baselines.classical import (
    select_mrmr_mid,
    select_sfs,
    select_siofs,
    select_stabl,
    select_svm_rfe,
)
from ckfs_hdf.baselines.common import (
     COMMON_COMPARATOR_NAMES,
    evaluate_diagnostic_controls,
    fit_predict_common_ovo_svm,
    prefilter_nonconstant_channels,
)

__all__ = [
    "COMMON_COMPARATOR_NAMES",
    "evaluate_diagnostic_controls",
    "fit_predict_common_ovo_svm",
    "prefilter_nonconstant_channels",
    "select_mrmr_mid",
    "select_sfs",
    "select_siofs",
    "select_stabl",
    "select_svm_rfe",
]
