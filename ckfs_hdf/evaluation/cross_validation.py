"""Repeated stratified grouped cross-validation runners for CKFS-HDF, ablations, and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ckfs_hdf.baselines.classical import (
    select_mrmr_mid,
    select_sfs,
    select_siofs,
    select_stabl,
    select_svm_rfe,
)
from ckfs_hdf.baselines.common import evaluate_diagnostic_controls, fit_predict_common_ovo_svm
from ckfs_hdf.core.classifier import ABLATION_SPECS, CKFSHDFClassifier, CKFSHDFConfig
from ckfs_hdf.data.encoding import MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema, validate_cohort_dataframe
from ckfs_hdf.evaluation.inference import (
    build_group_confusion_tensor,
    group_bootstrap_intervals,
    group_exchange_randomization,
    holm_adjust,
)
from ckfs_hdf.evaluation.metrics import (
    compute_confusion_metrics,
    compute_selection_stability,
    count_prediction_transitions,
)

PRIMARY_SEEDS: tuple[int, ...] = (355101, 355102, 355103, 355104, 355105)


@dataclass
class CVRunResult:
    """Out-of-fold predictions, selected panels, repeat metrics, and stability summary."""

    name: str
    predictions: np.ndarray              # shape (R, N)
    selected_panels: list[np.ndarray]    # length R * n_splits
    repeat_metrics: list[dict[str, float]]
    mean_metrics: dict[str, float]
    sd_metrics: dict[str, float]
    stability: dict[str, float | int]
    mean_train_seconds: float


def _aggregate_cv_outputs(
    name: str,
    y_true: np.ndarray,
    predictions: np.ndarray,
    panels: list[np.ndarray],
    train_times: list[float],
    n_total_fields: int,
) -> CVRunResult:
    rep_metrics = []
    for pred_rep in predictions:
        cm = np.bincount(3 * y_true + pred_rep, minlength=9).reshape(3, 3)
        rep_metrics.append(compute_confusion_metrics(cm))

    keys = list(rep_metrics[0].keys())
    mean_m = {k: float(np.mean([m[k] for m in rep_metrics])) for k in keys}
    sd_m = {
        k: float(np.std([m[k] for m in rep_metrics], ddof=1)) if len(rep_metrics) > 1 else 0.0
        for k in keys
    }
    stab = compute_selection_stability(panels, n_total_fields=n_total_fields) if len(panels) >= 2 else {}
    return CVRunResult(
        name=name,
        predictions=predictions,
        selected_panels=panels,
        repeat_metrics=rep_metrics,
        mean_metrics=mean_m,
        sd_metrics=sd_m,
        stability=stab,
        mean_train_seconds=float(np.mean(train_times)) if train_times else 0.0,
    )


def run_grouped_cv(
    df: pd.DataFrame,
    config: CKFSHDFConfig = CKFSHDFConfig(),
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    split_seeds: Sequence[int] = PRIMARY_SEEDS,
    n_splits: int = 5,
    name: str = "CKFS-HDF",
) -> CVRunResult:
    """Execute repeated stratified grouped K-fold CV with strict fold isolation."""
    data = validate_cohort_dataframe(df, schema)
    y = data[schema.label_col].to_numpy(dtype=int)
    groups = data[schema.group_col].to_numpy()

    preds = np.full((len(split_seeds), len(data)), -1, dtype=int)
    panels: list[np.ndarray] = []
    train_times: list[float] = []

    for r_idx, seed in enumerate(split_seeds):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        for fold_num, (tr_idx, te_idx) in enumerate(splitter.split(data, y, groups), start=1):
            if not set(groups[tr_idx]).isdisjoint(set(groups[te_idx])):
                raise AssertionError("Group leakage detected between train and test folds.")
            fold_cfg = config.with_updates(split_seed=int(seed), fold_number=fold_num)
            clf = CKFSHDFClassifier(config=fold_cfg, schema=schema)
            clf.fit(data.iloc[tr_idx])
            query_features_only = data.iloc[te_idx][list(schema.field_names)]
            preds[r_idx, te_idx] = clf.predict(query_features_only)
            panels.append(clf.selected_field_ids_.copy())
            train_times.append(clf.timing_["train_s"])

    if np.any(preds < 0):
        raise AssertionError("Incomplete out-of-fold assignment.")
    return _aggregate_cv_outputs(name, y, preds, panels, train_times, len(schema.fields))


def run_ablation_suite(
    df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    ablation_ids: Sequence[str] = tuple(ABLATION_SPECS.keys()),
    split_seeds: Sequence[int] = PRIMARY_SEEDS,
    n_splits: int = 5,
    budget_k: int = 32,
    n_bootstrap: int = 2000,
    n_exchange: int = 10000,
) -> pd.DataFrame:
    """Run paired ablations S01-F06 on identical grouped folds with Holm multiplicity adjustment."""
    data = validate_cohort_dataframe(df, schema)
    y = data[schema.label_col].to_numpy(dtype=int)
    groups = data[schema.group_col].to_numpy()

    cache: dict[CKFSHDFConfig, CVRunResult] = {}

    def get_run(cfg: CKFSHDFConfig, label: str) -> CVRunResult:
        adjusted_cfg = cfg.with_updates(budget_k=budget_k)
        if adjusted_cfg not in cache:
            cache[adjusted_cfg] = run_grouped_cv(
                data, adjusted_cfg, schema, split_seeds=split_seeds, n_splits=n_splits, name=label
            )
        return cache[adjusted_cfg]

    pair_tensors = []
    meta_rows = []
    for aid in ablation_ids:
        desc, left_cfg, right_cfg = ABLATION_SPECS[aid]
        left_res = get_run(left_cfg, f"{aid}_left")
        right_res = get_run(right_cfg, f"{aid}_right")
        left_cm = build_group_confusion_tensor(y, groups, left_res.predictions)
        right_cm = build_group_confusion_tensor(y, groups, right_res.predictions)
        ci = group_bootstrap_intervals(left_cm, right_cm, n_draws=n_bootstrap)
        trans = count_prediction_transitions(y, groups, left_res.predictions, right_res.predictions)
        pair_tensors.append((left_cm, right_cm))
        meta_rows.append((aid, desc, left_res, right_res, ci, trans))

    obs_pp, _, raw_p = group_exchange_randomization(pair_tensors, n_draws=n_exchange)
    holm_p = holm_adjust(raw_p)

    records = []
    for idx, (aid, desc, left_res, right_res, ci, trans) in enumerate(meta_rows):
        records.append(
            {
                "id": aid,
                "description": desc,
                "left_macro_f1": left_res.mean_metrics["macro_f1"],
                "right_macro_f1": right_res.mean_metrics["macro_f1"],
                "delta_macro_f1_pp": float(obs_pp[idx, 0]),
                "macro_f1_lo95_pp": ci["macro_f1_ci95_pp"][0],
                "macro_f1_hi95_pp": ci["macro_f1_ci95_pp"][1],
                "macro_f1_unadj_p": float(raw_p[idx, 0]),
                "macro_f1_holm_p": float(holm_p[idx, 0]),
                "delta_accuracy_pp": float(obs_pp[idx, 1]),
                "accuracy_unadj_p": float(raw_p[idx, 1]),
                "accuracy_holm_p": float(holm_p[idx, 1]),
                **trans,
            }
        )
    return pd.DataFrame(records)


def run_baseline_comparison(
    df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    selectors: Sequence[str] = ("mRMR-MID", "SVM-RFE", "SFS", "Stabl", "SIOFS"),
    include_neural: bool = False,
    include_diagnostics: bool = True,
    budget_k: int = 32,
    split_seeds: Sequence[int] = PRIMARY_SEEDS,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Compare CKFS-HDF against field-adapted selectors and diagnostic controls on identical folds."""
    data = validate_cohort_dataframe(df, schema)
    y = data[schema.label_col].to_numpy(dtype=int)
    groups = data[schema.group_col].to_numpy()

    ckfs_res = run_grouped_cv(
        data,
        CKFSHDFConfig(budget_k=budget_k),
        schema,
        split_seeds=split_seeds,
        n_splits=n_splits,
        name="CKFS-HDF",
    )

    selector_fns: dict[str, Callable[[pd.DataFrame, MultiChannelFieldEncoder], np.ndarray]] = {
        "mRMR-MID": lambda tr_df, enc: select_mrmr_mid(tr_df, schema, budget_k=budget_k),
        "SFS": lambda tr_df, enc: select_sfs(tr_df, schema, budget_k=budget_k),
        "SVM-RFE": lambda tr_df, enc: select_svm_rfe(enc.encoded_, budget_k=budget_k),  # type: ignore[arg-type]
        "Stabl": lambda tr_df, enc: select_stabl(enc.encoded_, budget_k=budget_k),      # type: ignore[arg-type]
        "SIOFS": lambda tr_df, enc: select_siofs(enc.encoded_, budget_k=budget_k),      # type: ignore[arg-type]
    }
    active_names = list(selectors)
    if include_neural:
        from ckfs_hdf.baselines.neural import (
            select_gradenfs,
            select_lassonet,
            select_sand,
            select_skinny_trees,
            select_stg,
        )

        neural_map: dict[str, Callable[[pd.DataFrame, MultiChannelFieldEncoder], np.ndarray]] = {
            "LassoNet": lambda tr_df, enc: select_lassonet(enc.encoded_, budget_k=budget_k),        # type: ignore[arg-type]
            "STG": lambda tr_df, enc: select_stg(enc.encoded_, budget_k=budget_k),                  # type: ignore[arg-type]
            "SAND": lambda tr_df, enc: select_sand(enc.encoded_, budget_k=budget_k),                # type: ignore[arg-type]
            "Skinny Trees": lambda tr_df, enc: select_skinny_trees(enc.encoded_, budget_k=budget_k),# type: ignore[arg-type]
            "GradEnFS": lambda tr_df, enc: select_gradenfs(enc.encoded_, budget_k=budget_k),        # type: ignore[arg-type]
        }
        selector_fns.update(neural_map)
        for nm in neural_map:
            if nm not in active_names:
                active_names.append(nm)

    results: list[CVRunResult] = [ckfs_res]
    diag_preds: dict[str, np.ndarray] = {}

    for sel_name in active_names:
        fn = selector_fns[sel_name]
        preds = np.full((len(split_seeds), len(data)), -1, dtype=int)
        panels: list[np.ndarray] = []
        times: list[float] = []
        for r_idx, seed in enumerate(split_seeds):
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            for tr_idx, te_idx in splitter.split(data, y, groups):
                t0 = perf_counter()
                enc = MultiChannelFieldEncoder(schema)
                tr_enc = enc.fit_encode(data.iloc[tr_idx])
                chosen = fn(data.iloc[tr_idx], enc)
                q_df = data.iloc[te_idx][list(schema.field_names)]
                preds[r_idx, te_idx] = fit_predict_common_ovo_svm(enc, tr_enc, q_df, chosen)
                times.append(perf_counter() - t0)
                panels.append(chosen)
        results.append(_aggregate_cv_outputs(sel_name, y, preds, panels, times, len(schema.fields)))

    if include_diagnostics:
        fold_cursor = 0
        for r_idx, seed in enumerate(split_seeds):
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
            for tr_idx, te_idx in splitter.split(data, y, groups):
                ckfs_panel = ckfs_res.selected_panels[fold_cursor]
                fold_cursor += 1
                q_df = data.iloc[te_idx][list(schema.field_names)]
                d_out = evaluate_diagnostic_controls(data.iloc[tr_idx], q_df, ckfs_panel, schema)
                for d_name, d_pred in d_out.items():
                    if d_name not in diag_preds:
                        diag_preds[d_name] = np.full((len(split_seeds), len(data)), -1, dtype=int)
                    diag_preds[d_name][r_idx, te_idx] = d_pred

    rows = []
    for res in results:
        rows.append(
            {
                "pipeline": res.name,
                "category": "primary",
                "budget_k": budget_k,
                "macro_f1": res.mean_metrics["macro_f1"],
                "accuracy": res.mean_metrics["accuracy"],
                "jaccard": float(res.stability.get("jaccard", float("nan"))),
                "kuncheva": float(res.stability.get("kuncheva", float("nan"))),
                "nogueira": float(res.stability.get("nogueira", float("nan"))),
                "mean_train_s": res.mean_train_seconds,
            }
        )
    for d_name, d_arr in diag_preds.items():
        d_res = _aggregate_cv_outputs(d_name, y, d_arr, [], [], len(schema.fields))
        rows.append(
            {
                "pipeline": d_name,
                "category": "diagnostic_control",
                "budget_k": len(schema.fields) if d_name == "All68" else budget_k,
                "macro_f1": d_res.mean_metrics["macro_f1"],
                "accuracy": d_res.mean_metrics["accuracy"],
                "jaccard": float("nan"),
                "kuncheva": float("nan"),
                "nogueira": float("nan"),
                "mean_train_s": 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_parameter_sweeps(
    df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    budgets: Sequence[int] = (8, 16, 24, 32, 40),
    penalties: Sequence[float] = (0.5, 1.0, 2.0),
    amplitudes: Sequence[float] = (0.0, 0.25, 0.5),
    tree_counts: Sequence[int] = (16, 48, 96),
    split_seeds: Sequence[int] = PRIMARY_SEEDS,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Evaluate field-budget and single-parameter sensitivity sweeps."""
    configs: list[CKFSHDFConfig] = []
    seen: set[CKFSHDFConfig] = set()
    for k in budgets:
        cfg = CKFSHDFConfig(budget_k=int(k))
        if cfg not in seen:
            seen.add(cfg)
            configs.append(cfg)
    for b in penalties:
        cfg = CKFSHDFConfig(penalty_multiplier_b=float(b))
        if cfg not in seen:
            seen.add(cfg)
            configs.append(cfg)
    for a in amplitudes:
        cfg = CKFSHDFConfig(amplitude_a=float(a))
        if cfg not in seen:
            seen.add(cfg)
            configs.append(cfg)
    for l_trees in tree_counts:
        cfg = CKFSHDFConfig(n_trees_l=int(l_trees))
        if cfg not in seen:
            seen.add(cfg)
            configs.append(cfg)

    rows = []
    for cfg in configs:
        res = run_grouped_cv(df, cfg, schema, split_seeds=split_seeds, n_splits=n_splits)
        rows.append(
            {
                "K": cfg.budget_k,
                "b": cfg.penalty_multiplier_b,
                "a": cfg.amplitude_a,
                "L": cfg.n_trees_l,
                "macro_f1": res.mean_metrics["macro_f1"],
                "accuracy": res.mean_metrics["accuracy"],
                "train_mean_s": res.mean_train_seconds,
            }
        )
    return pd.DataFrame(rows)
