"""Schema contracts, preprocessing, profile matching, encoding, and synthetic data tools."""

from ckfs_hdf.data.cleaning import link_matching_profiles
from ckfs_hdf.data.encoding import EncodedFold, MultiChannelFieldEncoder
from ckfs_hdf.data.schema import (
    CANONICAL_68_FIELDS,
    FieldSpec,
    TabularCohortSchema,
    load_tabular_csv,
    validate_cohort_dataframe,
)
from ckfs_hdf.data.synthetic import make_synthetic_cohort

__all__ = [
    "CANONICAL_68_FIELDS",
    "EncodedFold",
    "FieldSpec",
    "MultiChannelFieldEncoder",
    "TabularCohortSchema",
    "link_matching_profiles",
    "load_tabular_csv",
    "make_synthetic_cohort",
    "validate_cohort_dataframe",
]
