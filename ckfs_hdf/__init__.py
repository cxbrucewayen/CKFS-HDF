"""Public API for Class-Aware Kernel Feature Selection with Heterogeneous Decision Fusion."""

from ckfs_hdf.core.classifier import CKFSHDFClassifier, CKFSHDFConfig
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, FieldSpec, TabularCohortSchema
from ckfs_hdf.data.synthetic import make_synthetic_cohort
from ckfs_hdf.evaluation.cross_validation import run_ablation_suite, run_grouped_cv

__version__ = "1.0.0"

__all__ = [
    "CANONICAL_68_FIELDS",
    "CKFSHDFClassifier",
    "CKFSHDFConfig",
    "FieldSpec",
    "TabularCohortSchema",
    "make_synthetic_cohort",
    "run_ablation_suite",
    "run_grouped_cv",
]
