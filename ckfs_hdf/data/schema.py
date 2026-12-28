"""Canonical 68-field tabular assay schema and user dataset validation contracts.

No clinical records are bundled in this package. Users running experiments on
private cohorts supply a local CSV or pandas DataFrame matching either the
canonical 68-field schema or a custom ``TabularCohortSchema``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FieldSpec:
    """Metadata for one original clinical or tabular field."""

    field_id: int
    name: str
    panel: str
    is_categorical: bool = False
    is_excluded_by_default: bool = False
    is_mandatory_by_default: bool = False


@dataclass(frozen=True)
class TabularCohortSchema:
    """Field-level structural contract for whole-field feature selection."""

    fields: tuple[FieldSpec, ...]
    label_col: str = "label"
    group_col: str = "group_id"
    n_classes: int = 3

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    @property
    def categorical_names(self) -> frozenset[str]:
        return frozenset(f.name for f in self.fields if f.is_categorical)

    @property
    def categorical_indices(self) -> tuple[int, ...]:
        return tuple(f.field_id for f in self.fields if f.is_categorical)

    @property
    def excluded_indices(self) -> tuple[int, ...]:
        return tuple(f.field_id for f in self.fields if f.is_excluded_by_default)

    @property
    def mandatory_indices(self) -> tuple[int, ...]:
        return tuple(f.field_id for f in self.fields if f.is_mandatory_by_default)

    @property
    def age_index(self) -> int | None:
        for f in self.fields:
            if f.is_mandatory_by_default or f.name.lower() == "age":
                return f.field_id
        return None

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        label_col: str = "label",
        group_col: str = "group_id",
        categorical_cols: Sequence[str] = (),
        excluded_cols: Sequence[str] = (),
        mandatory_cols: Sequence[str] = (),
        n_classes: int = 3,
    ) -> "TabularCohortSchema":
        reserved = {label_col, group_col}
        cat_set = set(categorical_cols)
        exc_set = set(excluded_cols)
        man_set = set(mandatory_cols)
        specs: list[FieldSpec] = []
        for idx, col in enumerate(c for c in df.columns if c not in reserved):
            is_cat = col in cat_set or str(df[col].dtype) in ("object", "category", "string", "bool")
            specs.append(
                FieldSpec(
                    field_id=idx,
                    name=col,
                    panel="custom",
                    is_categorical=is_cat,
                    is_excluded_by_default=col in exc_set,
                    is_mandatory_by_default=col in man_set,
                )
            )
        return cls(fields=tuple(specs), label_col=label_col, group_col=group_col, n_classes=n_classes)


_RAW_68_SPEC: tuple[tuple[int, str, str, bool], ...] = (
    (0, "Sex", "demographic", True),
    (1, "Age", "demographic", False),
    (2, "Leukocyte count", "blood_count", False),
    (3, "Lymphocyte fraction", "blood_count", False),
    (4, "Monocyte fraction", "blood_count", False),
    (5, "Neutrophil fraction", "blood_count", False),
    (6, "Eosinophil fraction", "blood_count", False),
    (7, "Basophil fraction", "blood_count", False),
    (8, "Lymphocyte count", "blood_count", False),
    (9, "Monocyte count", "blood_count", False),
    (10, "Neutrophil count", "blood_count", False),
    (11, "Basophil count", "blood_count", False),
    (12, "Eosinophil count", "blood_count", False),
    (13, "Erythrocyte count", "blood_count", False),
    (14, "Haemoglobin", "blood_count", False),
    (15, "Haematocrit", "blood_count", False),
    (16, "MCV", "blood_count", False),
    (17, "MCH", "blood_count", False),
    (18, "MCHC", "blood_count", False),
    (19, "RDW", "blood_count", False),
    (20, "Platelet count", "blood_count", False),
    (21, "MPV", "blood_count", False),
    (22, "PDW", "blood_count", False),
    (23, "Plateletcrit", "blood_count", False),
    (24, "Total protein", "biochemistry", False),
    (25, "Albumin", "biochemistry", False),
    (26, "Globulin", "biochemistry", False),
    (27, "Albumin/globulin", "biochemistry", False),
    (28, "ALT", "biochemistry", False),
    (29, "AST", "biochemistry", False),
    (30, "AST/ALT", "biochemistry", False),
    (31, "GGT", "biochemistry", False),
    (32, "ALP", "biochemistry", False),
    (33, "Total bilirubin", "biochemistry", False),
    (34, "Direct bilirubin", "biochemistry", False),
    (35, "Indirect bilirubin", "biochemistry", False),
    (36, "Total bile acids", "biochemistry", False),
    (37, "Urea", "biochemistry", False),
    (38, "Creatinine", "biochemistry", False),
    (39, "Uric acid", "biochemistry", False),
    (40, "Potassium", "biochemistry", False),
    (41, "Sodium", "biochemistry", False),
    (42, "Chloride", "biochemistry", False),
    (43, "Calcium", "biochemistry", False),
    (44, "Magnesium", "biochemistry", False),
    (45, "Phosphorus", "biochemistry", False),
    (46, "Total cholesterol", "biochemistry", False),
    (47, "Triglycerides", "biochemistry", False),
    (48, "HDL cholesterol", "biochemistry", False),
    (49, "LDL cholesterol", "biochemistry", False),
    (50, "Apolipoprotein A1", "biochemistry", False),
    (51, "Apolipoprotein B", "biochemistry", False),
    (52, "LDH", "biochemistry", False),
    (53, "Lipoprotein (a)", "biochemistry", False),
    (54, "Homocysteine", "biochemistry", False),
    (55, "AFP", "tumor_markers", False),
    (56, "CEA", "tumor_markers", False),
    (57, "CA 19-9", "tumor_markers", False),
    (58, "Stool colour", "stool_tests", True),
    (59, "Stool consistency", "stool_tests", True),
    (60, "Faecal occult blood", "stool_tests", True),
    (61, "Prothrombin time", "coagulation", False),
    (62, "INR", "coagulation", False),
    (63, "Partial thromboplastin time", "coagulation", False),
    (64, "PTT ratio", "coagulation", False),
    (65, "Thrombin time", "coagulation", False),
    (66, "Fibrinogen", "coagulation", False),
    (67, "D-dimer", "coagulation", False),
)

CANONICAL_68_FIELDS = TabularCohortSchema(
    fields=tuple(
        FieldSpec(
            field_id=fid,
            name=name,
            panel=panel,
            is_categorical=is_cat,
            is_excluded_by_default=(fid == 0),
            is_mandatory_by_default=(fid == 1),
        )
        for fid, name, panel, is_cat in _RAW_68_SPEC
    )
)


def export_schema_json(path: Path, schema: TabularCohortSchema = CANONICAL_68_FIELDS) -> None:
    payload = {
        "n_fields": len(schema.fields),
        "label_col": schema.label_col,
        "group_col": schema.group_col,
        "n_classes": schema.n_classes,
        "fields": [asdict(f) for f in schema.fields],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def validate_cohort_dataframe(
    df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
) -> pd.DataFrame:
    """Validate required columns, class labels {0, 1, 2}, and group identifiers."""
    missing_cols = [name for name in schema.field_names if name not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing {len(missing_cols)} schema fields, e.g. {missing_cols[:5]}")
    if schema.label_col not in df.columns:
        raise ValueError(f"Dataset must contain integer class column '{schema.label_col}'.")

    out = df.copy()
    labels = out[schema.label_col].to_numpy(dtype=int)
    expected_classes = np.arange(schema.n_classes)
    if not np.isin(labels, expected_classes).all():
        raise ValueError(f"Labels must take values in {expected_classes.tolist()}.")
    counts = np.bincount(labels, minlength=schema.n_classes)
    if counts.min() <= 0:
        raise ValueError(f"Every class must have positive count; got {counts.tolist()}.")

    if schema.group_col not in out.columns:
        out[schema.group_col] = np.arange(len(out), dtype=int)
    return out


def load_tabular_csv(
    csv_path: str | Path,
    schema: TabularCohortSchema | None = CANONICAL_68_FIELDS,
    *,
    auto_link_profiles: bool = False,
) -> tuple[pd.DataFrame, TabularCohortSchema]:
    """Load an external CSV dataset without modifying the source file."""
    df = pd.read_csv(csv_path)
    active_schema = schema if schema is not None else TabularCohortSchema.from_dataframe(df)
    validated = validate_cohort_dataframe(df, active_schema)
    if auto_link_profiles:
        from ckfs_hdf.data.cleaning import link_matching_profiles

        validated[active_schema.group_col] = link_matching_profiles(validated, active_schema)
    return validated, active_schema
