"""Deterministic synthetic multi-channel 68-field tabular cohort generator.

Generates realistic non-clinical synthetic laboratory data exhibiting:
- asymmetric three-class discriminative structure (normal, polyp, cancer),
- heavy-tailed skewed concentrations and nonlinear age confounding,
- multi-channel numerical + missingness and multi-level categorical fields,
- grouped duplicate/near-duplicate profile clusters for StratifiedGroupKFold.

Contains zero real patient values or hospital distribution parameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema


def make_synthetic_cohort(
    n_samples: int = 240,
    *,
    class_proportions: tuple[float, float, float] = (0.40, 0.18, 0.42),
    seed: int = 202601,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
) -> pd.DataFrame:
    """Create a deterministic synthetic multi-channel cohort matching ``schema``."""
    if n_samples < 30:
        raise ValueError("n_samples must be at least 30 for stratified grouped 5-fold CV.")
    rng = np.random.default_rng(seed)
    probs = np.asarray(class_proportions, dtype=float)
    probs /= probs.sum()

    n0 = int(round(n_samples * probs[0]))
    n1 = int(round(n_samples * probs[1]))
    n2 = n_samples - n0 - n1
    labels = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int), np.full(n2, 2, dtype=int)])
    perm = rng.permutation(n_samples)
    labels = labels[perm]

    # Assign 4-6 paired profile groups so group-synchronized CV and inference are exercised.
    n_groups = max(15, n_samples - max(3, n_samples // 40))
    base_groups = np.arange(n_groups, dtype=int)
    extra_groups = rng.choice(base_groups[: max(1, n_groups // 3)], size=n_samples - n_groups, replace=True)
    # Keep group labels homogeneous within each group.
    group_ids = np.arange(n_samples, dtype=int)
    for dup_idx, target_idx in enumerate(extra_groups):
        same_class = np.flatnonzero(labels == labels[n_groups + dup_idx])
        anchor = int(same_class[target_idx % len(same_class)])
        group_ids[n_groups + dup_idx] = group_ids[anchor]
    _, group_ids = np.unique(group_ids, return_inverse=True)

    age = np.clip(rng.normal(loc=52.0 + 5.0 * labels, scale=11.5, size=n_samples), 20.0, 86.0)
    age_centered = (age - age.mean()) / 12.0

    cols: dict[str, object] = {}
    for spec in schema.fields:
        j = spec.field_id
        if spec.name == "Sex" or (j == 0 and spec.is_categorical):
            sex_prob = np.where(labels == 1, 0.35, np.where(labels == 2, 0.58, 0.48))
            cols[spec.name] = np.where(rng.random(n_samples) < sex_prob, "M", "F")
            continue
        if spec.name == "Age" or j == 1:
            cols[spec.name] = np.round(age, 1)
            continue

        if spec.is_categorical:
            # Qualitative stool-like multi-level assay with selective missingness.
            p_pos = np.where(labels == 2, 0.62, np.where(labels == 1, 0.28, 0.07))
            p_weak = np.where(labels == 1, 0.25, 0.12)
            draw = rng.random(n_samples)
            vals = np.where(draw < p_pos, "positive", np.where(draw < p_pos + p_weak, "weak", "negative")).astype(object)
            miss_rate = np.where(labels == 0, 0.55, np.where(labels == 1, 0.35, 0.15))
            vals[rng.random(n_samples) < miss_rate] = np.nan
            cols[spec.name] = vals
            continue

        # Construct asymmetric class-specific numerical biomarkers + heavy tails + age drift.
        z = rng.normal(0.0, 1.0, size=n_samples)
        if j in (13, 14, 15, 18, 25):
            # Polyp- and anemia-sensitive biomarker block
            shift = np.where(labels == 1, -1.05, np.where(labels == 2, -0.55, 0.45))
        elif j in (7, 19, 54, 55, 56, 57):
            # Cancer-specific heavy-tailed biomarker block (analogous to homocysteine / tumor markers)
            shift = np.where(labels == 2, 1.25, np.where(labels == 1, -0.10, -0.35))
            z = np.sinh(0.85 * z)
        elif j in (32, 38, 39, 43, 61, 65, 66):
            # Normal-vs-lesion and nonlinear rank-sensitive block
            shift = np.where(labels == 0, 0.75, np.where(labels == 1, 0.15, -0.60))
            z = np.sign(z) * (np.abs(z) ** 1.35)
        else:
            # Weak or pure-noise background assay
            weak = 0.18 if (j % 5 == 0) else 0.0
            shift = weak * (labels - 1.0)

        age_slope = 0.45 * ((j % 7) - 3) / 3.0
        raw_val = 10.0 + 2.5 * (shift + age_slope * age_centered + 0.85 * z)
        # Positive skewed laboratory scale
        conc = np.log1p(np.exp(raw_val / 4.0)) * 4.0

        miss_prob = 0.0
        if j in (55, 56, 57):
            miss_prob = np.where(labels == 0, 0.35, np.where(labels == 1, 0.18, 0.04))
        elif j % 4 == 0:
            miss_prob = 0.08
        mask = rng.random(n_samples) < miss_prob
        conc = np.where(mask, np.nan, conc)
        cols[spec.name] = conc

    df = pd.DataFrame(cols)
    df[schema.label_col] = labels
    df[schema.group_col] = group_ids
    return df
