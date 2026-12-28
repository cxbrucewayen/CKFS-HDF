"""Fold-internal multi-channel tabular encoder and field-variance balancing.

Strictly estimates medians, observed categorical levels, channel means, and
population standard deviations (ddof=0) on the training fold alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema


@dataclass
class EncodedFold:
    """Encoded training matrix and frozen transformation state for one fold."""

    x: np.ndarray
    y: np.ndarray
    owner: np.ndarray
    field_names: tuple[str, ...]
    categorical_names: frozenset[str]
    transforms: dict[str, float | np.ndarray]
    scaler: StandardScaler


def _encode_categorical_column(series: pd.Series, levels: np.ndarray) -> np.ndarray:
    filled = series.fillna("_NA_").astype(str).to_numpy()
    return (filled[:, None] == levels[None, :]).astype(float)


def _encode_numerical_column(series: pd.Series, fill_value: float) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    missing = np.isnan(arr)
    imputed = np.where(missing, fill_value, arr)
    return np.column_stack([imputed, missing.astype(float)])


def field_balance_divisors(x: np.ndarray, owner: np.ndarray, n_fields: int | None = None) -> np.ndarray:
    """Compute per-channel divisor sqrt(max(1, d_j)) where d_j counts nonconstant channels in field j."""
    min_len = int(owner.max()) + 1 if n_fields is None else max(n_fields, int(owner.max()) + 1)
    nonconstant = np.ptp(x, axis=0) > 0
    counts = np.bincount(owner[nonconstant], minlength=min_len)
    return np.sqrt(np.maximum(counts[owner], 1)).astype(float)


class MultiChannelFieldEncoder:
    """Fit on a training DataFrame and transform either all fields or a selected subset I."""

    def __init__(self, schema: TabularCohortSchema = CANONICAL_68_FIELDS) -> None:
        self.schema = schema
        self.encoded_: EncodedFold | None = None

    def fit_encode(self, train_df: pd.DataFrame) -> EncodedFold:
        transforms: dict[str, float | np.ndarray] = {}
        blocks: list[np.ndarray] = []
        cat_names = self.schema.categorical_names
        field_names = self.schema.field_names

        for name in field_names:
            col = train_df[name]
            if name in cat_names:
                filled = col.fillna("_NA_").astype(str)
                levels = pd.unique(filled)
                levels_arr = np.asarray(levels, dtype=object)
                transforms[name] = levels_arr
                blocks.append(_encode_categorical_column(col, levels_arr))
            else:
                numeric = pd.to_numeric(col, errors="coerce")
                median_val = float(numeric.median()) if numeric.notna().any() else 0.0
                transforms[name] = median_val
                blocks.append(_encode_numerical_column(col, median_val))

        raw_matrix = np.hstack(blocks)
        scaler = StandardScaler().fit(raw_matrix)
        owner = np.repeat(np.arange(len(field_names), dtype=int), [b.shape[1] for b in blocks])
        y = train_df[self.schema.label_col].to_numpy(dtype=int)

        self.encoded_ = EncodedFold(
            x=scaler.transform(raw_matrix),
            y=y,
            owner=owner,
            field_names=field_names,
            categorical_names=cat_names,
            transforms=transforms,
            scaler=scaler,
        )
        return self.encoded_

    def transform_subset(
        self,
        query_df: pd.DataFrame,
        selected_field_ids: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode only ``selected_field_ids`` in ascending original field index order."""
        if self.encoded_ is None:
            raise RuntimeError("Call fit_encode on training records before transform_subset.")
        enc = self.encoded_
        ordered_ids = np.sort(np.unique(np.asarray(selected_field_ids, dtype=int)))
        mask = np.isin(enc.owner, ordered_ids)
        subset_owner = enc.owner[mask]

        blocks: list[np.ndarray] = []
        for fid in ordered_ids:
            name = enc.field_names[int(fid)]
            if name not in query_df.columns:
                raise KeyError(f"Query DataFrame is missing selected field '{name}'.")
            state = enc.transforms[name]
            if isinstance(state, np.ndarray):
                blocks.append(_encode_categorical_column(query_df[name], state))
            else:
                blocks.append(_encode_numerical_column(query_df[name], float(state)))

        raw_sub = np.hstack(blocks)
        standardized = (raw_sub - enc.scaler.mean_[mask]) / enc.scaler.scale_[mask]
        return standardized, subset_owner
