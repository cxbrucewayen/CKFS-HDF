"""Evaluation metrics, stability indices, grouped resampling inference, and CV runners."""

from ckfs_hdf.evaluation.cross_validation import (
    CVRunResult,
    run_ablation_suite,
    run_baseline_comparison,
    run_grouped_cv,
    run_parameter_sweeps,
)
from ckfs_hdf.evaluation.inference import (
    group_bootstrap_intervals,
    group_exchange_randomization,
    holm_adjust,
    paired_group_inference,
)
from ckfs_hdf.evaluation.metrics import (
    compute_confusion_metrics,
    compute_selection_stability,
    count_prediction_transitions,
)

__all__ = [
    "CVRunResult",
    "compute_confusion_metrics",
    "compute_selection_stability",
    "count_prediction_transitions",
    "group_bootstrap_intervals",
    "group_exchange_randomization",
    "holm_adjust",
    "paired_group_inference",
    "run_ablation_suite",
    "run_baseline_comparison",
    "run_grouped_cv",
    "run_parameter_sweeps",
]
