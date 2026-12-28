"""Common C=1 OVO RBF SVM comparator, channel pre-filtering, and post-hoc diagnostic controls."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.svm import SVC

from ckfs_hdf.data.encoding import EncodedFold, MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema

COMMON_COMPARATOR_NAMES: tuple[str, ...] = (
    "mRMR-MID",
    "SFS",
    "SVM-RFE",
    "Stabl",
    "SIOFS",
    "LassoNet",
    "STG",
    "SAND",
    "Skinny Trees",
    "GradEnFS",
)


def make_common_ovo_svm(c_penalty: float = 1.0) -> SVC:
    """Common class-balanced OVO RBF SVM with variance-scaled bandwidth."""
    return SVC(
        C=float(c_penalty),
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        decision_function_shape="ovo",
    )


def prefilter_nonconstant_channels(encoded: EncodedFold) -> tuple[np.ndarray, np.ndarray]:
    """Filter constant training channels (ptp == 0) before matrix-based baseline selectors."""
    keep = np.ptp(encoded.x, axis=0) > 0
    return encoded.x[:, keep], encoded.owner[keep]


def fit_predict_common_ovo_svm(
    encoder: MultiChannelFieldEncoder,
    train_encoded: EncodedFold,
    query_df: pd.DataFrame,
    selected_field_ids: Sequence[int],
    *,
    c_penalty: float = 1.0,
) -> np.ndarray:
    """Supply ALL encoded channels of ``selected_field_ids`` to the common C=1 OVO RBF SVM."""
    ordered_ids = np.sort(np.unique(np.asarray(selected_field_ids, dtype=int)))
    mask = np.isin(train_encoded.owner, ordered_ids)
    x_train_sub = train_encoded.x[:, mask]
    x_query_sub, _ = encoder.transform_subset(query_df, ordered_ids)
    return make_common_ovo_svm(c_penalty=c_penalty).fit(x_train_sub, train_encoded.y).predict(x_query_sub)


def _extract_missingness_only_channels(
    encoder: MultiChannelFieldEncoder,
    train_encoded: EncodedFold,
    query_df: pd.DataFrame,
    candidate_field_ids: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Retain only missingness-indicator channels for numerical fields and _NA_ level for categoricals."""
    ordered_ids = np.sort(np.unique(np.asarray(candidate_field_ids, dtype=int)))
    x_query_all, sub_owner = encoder.transform_subset(query_df, ordered_ids)
    mask_train_all = np.isin(train_encoded.owner, ordered_ids)
    x_train_all = train_encoded.x[:, mask_train_all]

    keep_cols: list[int] = []
    offset = 0
    for fid in ordered_ids:
        fname = train_encoded.field_names[int(fid)]
        width = int(np.sum(sub_owner == fid))
        state = train_encoded.transforms[fname]
        if isinstance(state, np.ndarray):
            na_hits = np.flatnonzero(state == "_NA_")
            if len(na_hits):
                keep_cols.append(offset + int(na_hits[0]))
        else:
            # Numerical block is [imputed_value, missing_indicator]
            if width >= 2:
                keep_cols.append(offset + 1)
        offset += width

    if not keep_cols:
        return np.zeros((len(train_encoded.x), 1)), np.zeros((len(query_df), 1))
    cols = np.asarray(keep_cols, dtype=int)
    return x_train_all[:, cols], x_query_all[:, cols]


def evaluate_diagnostic_controls(
    train_df: pd.DataFrame,
    query_df: pd.DataFrame,
    ckfs_selected_ids: Sequence[int],
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
) -> dict[str, np.ndarray]:
    """Run All68, No_sex_67, CKFS32_common_SVC, and missingness diagnostic controls on one fold."""
    encoder = MultiChannelFieldEncoder(schema)
    enc = encoder.fit_encode(train_df)
    n_fields = len(schema.fields)
    all_ids = np.arange(n_fields, dtype=int)
    non_sex_ids = np.array([j for j in all_ids if j not in set(schema.excluded_indices)], dtype=int)
    assay_ids = np.array(
        [j for j in non_sex_ids if j not in set(schema.mandatory_indices)],
        dtype=int,
    )
    stool_and_cea = {
        f.field_id
        for f in schema.fields
        if f.panel == "stool_tests" or f.name.upper() == "CEA"
    }
    blood_biochem_coag = np.array([j for j in non_sex_ids if j not in stool_and_cea], dtype=int)

    preds: dict[str, np.ndarray] = {
        "All68": fit_predict_common_ovo_svm(encoder, enc, query_df, all_ids),
        "No_sex_67": fit_predict_common_ovo_svm(encoder, enc, query_df, non_sex_ids),
        "CKFS32_common_SVC": fit_predict_common_ovo_svm(encoder, enc, query_df, ckfs_selected_ids),
    }
    if len(blood_biochem_coag) > 0:
        preds["No_sex_without_stool_CEA"] = fit_predict_common_ovo_svm(
            encoder, enc, query_df, blood_biochem_coag
        )
    if len(assay_ids) > 0:
        xm_tr, xm_te = _extract_missingness_only_channels(encoder, enc, query_df, assay_ids)
        preds["Missing_only"] = make_common_ovo_svm().fit(xm_tr, enc.y).predict(xm_te)
    return preds
