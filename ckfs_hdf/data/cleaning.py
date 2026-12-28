"""Laboratory profile matching and white-blood-cell differential alignment.

Implements the exact panel-level duplicate and near-duplicate grouping rule
described in Section IV-A and Supplementary Section S2-B (tolerance 1e-10,
minimum agreements 18 blood-count, 20 biochemistry, or 7 coagulation assays,
plus exact full-feature duplicate linking).
"""

from __future__ import annotations

from itertools import permutations
from typing import Mapping

import numpy as np
import pandas as pd

from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema

_DIFF_FRACTIONS = (
    "Lymphocyte fraction",
    "Monocyte fraction",
    "Neutrophil fraction",
    "Basophil fraction",
    "Eosinophil fraction",
)
_DIFF_COUNTS = (
    "Lymphocyte count",
    "Monocyte count",
    "Neutrophil count",
    "Basophil count",
    "Eosinophil count",
)


def align_wbc_differential_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Check WBC differential counts against WBC * fraction / 100 and resolve swapped triplets."""
    required = {"Leukocyte count", *_DIFF_FRACTIONS, *_DIFF_COUNTS}
    if not required.issubset(df.columns):
        return df.copy()

    out = df.copy()
    recorded = out[list(_DIFF_COUNTS)].to_numpy(dtype=float)
    expected = (
        out[list(_DIFF_FRACTIONS)].to_numpy(dtype=float)
        * out["Leukocyte count"].to_numpy(dtype=float)[:, None]
        / 100.0
    )
    tolerance = 0.055 + 0.03 * expected
    error = np.abs(recorded - expected)
    flagged = np.flatnonzero(np.any(error > tolerance, axis=1))

    for row_idx in flagged:
        orderings: list[tuple[float, tuple[float, ...]]] = []
        if np.isfinite(recorded[row_idx, 2:]).all() and np.isfinite(expected[row_idx, 2:]).all():
            for perm in permutations(recorded[row_idx, 2:]):
                residual = np.abs(np.asarray(perm) - expected[row_idx, 2:])
                if np.all(residual <= tolerance[row_idx, 2:]):
                    orderings.append((float(residual.sum()), tuple(float(v) for v in perm)))
        candidates = sorted(set(orderings))
        best = candidates[0] if candidates else None
        resolved = bool(
            best
            and (error[row_idx, 2:].sum() - best[0] > 0.10)
            and (len(candidates) == 1 or candidates[1][0] - best[0] > 0.005)
        )
        if resolved and best is not None:
            for offset, replacement in enumerate(best[1], start=2):
                out.iat[row_idx, out.columns.get_loc(_DIFF_COUNTS[offset])] = replacement
        for col_idx in np.flatnonzero(error[row_idx] > tolerance[row_idx]):
            if resolved and col_idx >= 2:
                continue
            out.iat[row_idx, out.columns.get_loc(_DIFF_COUNTS[col_idx])] = np.nan
    return out


def link_matching_profiles(
    df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    atol: float = 1e-10,
    min_agreements: Mapping[str, int] | None = None,
) -> np.ndarray:
    """Group records whose jointly observed panel values agree within ``atol`` with zero conflicts."""
    thresholds = dict({"blood_count": 18, "biochemistry": 20, "coagulation": 7})
    if min_agreements is not None:
        thresholds.update(min_agreements)

    n = len(df)
    parents = list(range(n))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = root(i), root(j)
        if ri != rj:
            low, high = (ri, rj) if ri < rj else (rj, ri)
            parents[high] = low

    panel_columns: dict[str, list[str]] = {}
    for panel_name in thresholds:
        cols = [
            f.name
            for f in schema.fields
            if f.panel in (
                (panel_name, "tumor_markers") if panel_name == "biochemistry" else (panel_name,)
            )
            and not f.is_categorical
        ]
        if len(cols) >= thresholds[panel_name]:
            panel_columns[panel_name] = cols

    for panel_name, cols in panel_columns.items():
        min_same = thresholds[panel_name]
        passes = [False, True] if (panel_name == "blood_count" and set(_DIFF_COUNTS[2:]).issubset(cols)) else [False]
        for sort_granulocytes in passes:
            values = df[cols].to_numpy(dtype=float, copy=True)
            complete = np.ones(n, dtype=bool)
            if sort_granulocytes:
                pos = [cols.index(c) for c in _DIFF_COUNTS[2:]]
                complete = np.isfinite(values[:, pos]).all(axis=1)
                values[:, pos] = np.sort(values[:, pos], axis=1)
            for i in range(n - 1):
                if sort_granulocytes and not complete[i]:
                    continue
                tail = values[i + 1 :]
                equal = np.isclose(tail, values[i], rtol=0.0, atol=atol)
                comparable = np.isfinite(tail) & np.isfinite(values[i])
                matched = (equal.sum(axis=1) >= min_same) & ~np.any(comparable & ~equal, axis=1)
                if sort_granulocytes:
                    matched &= complete[i + 1 :]
                for offset in np.flatnonzero(matched):
                    union(i, i + 1 + int(offset))

    signatures: dict[tuple[object, ...], int] = {}
    field_cols = list(schema.field_names)
    for i, row in enumerate(df[field_cols].itertuples(index=False, name=None)):
        sig = tuple(None if pd.isna(v) else v for v in row)
        if sig in signatures:
            union(signatures[sig], i)
        else:
            signatures[sig] = i

    roots = np.array([root(i) for i in range(n)], dtype=int)
    _, compact_ids = np.unique(roots, return_inverse=True)
    return compact_ids.astype(int)
