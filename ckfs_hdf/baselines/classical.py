"""Classical and statistical field-adapted selectors: mRMR-MID, SFS, SVM-RFE, Stabl, SIOFS."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import LinearSVC

from ckfs_hdf.baselines.common import make_common_ovo_svm, prefilter_nonconstant_channels
from ckfs_hdf.data.encoding import EncodedFold, MultiChannelFieldEncoder
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, TabularCohortSchema
from ckfs_hdf.evaluation.metrics import compute_confusion_metrics


def _plug_in_mi_matrix(discrete_columns: list[np.ndarray]) -> np.ndarray:
    """Exact plug-in mutual information matrix in nats across discrete factor columns."""
    one_hots = []
    for col in discrete_columns:
        _, inv = np.unique(col, return_inverse=True)
        one_hots.append(np.eye(int(inv.max()) + 1, dtype=float)[inv])
    stacked = np.hstack(one_hots)
    marginals = stacked.mean(axis=0)
    joint = (stacked.T @ stacked) / float(len(stacked))
    denom = np.outer(marginals, marginals)
    terms = joint * np.log(np.divide(joint, denom, out=np.ones_like(joint), where=joint > 0))
    terms = np.where(joint > 0, terms, 0.0)
    offsets = np.cumsum([0] + [b.shape[1] for b in one_hots[:-1]])
    return np.add.reduceat(np.add.reduceat(terms, offsets, axis=0), offsets, axis=1)


def select_mrmr_mid(
    train_df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    budget_k: int = 32,
) -> np.ndarray:
    """mRMR-MID using 5 training-rank bins for continuous fields and separate missing codes."""
    factors = [train_df[schema.label_col].to_numpy(dtype=int)]
    cat_names = schema.categorical_names
    for name in schema.field_names:
        s = train_df[name]
        if name not in cat_names:
            numeric = pd.to_numeric(s, errors="coerce")
            binned = np.floor((numeric.rank(method="average", pct=True) - 1e-6) * 5.0)
            factors.append(pd.factorize(binned, use_na_sentinel=True)[0])
        else:
            factors.append(pd.factorize(s.astype(object), use_na_sentinel=True)[0])

    mi = _plug_in_mi_matrix(factors)
    valid = list(range(len(schema.fields)))
    chosen: list[int] = []
    for _ in range(min(budget_k, len(valid))):
        scores = mi[0, 1:].copy()
        if chosen:
            scores -= mi[1:, 1:][:, chosen].mean(axis=1)
        rest = [j for j in valid if j not in chosen]
        winner = rest[int(np.argmax(scores[rest]))]
        chosen.append(winner)
    return np.asarray(chosen, dtype=int)


def select_svm_rfe(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    seed: int = 42,
) -> np.ndarray:
    """Linear OVR SVM-RFE summing squared primal weights over classes and nonconstant channels."""
    x_nc, owner_nc = prefilter_nonconstant_channels(encoded)
    keep = sorted(int(i) for i in np.unique(owner_nc))
    n_total = len(encoded.field_names)
    while len(keep) > budget_k:
        mask = np.isin(owner_nc, keep)
        clf = LinearSVC(
            C=1.0,
            dual=False,
            class_weight="balanced",
            max_iter=10000,
            random_state=seed,
        ).fit(x_nc[:, mask], encoded.y)
        sq_weights = (clf.coef_**2).sum(axis=0)
        field_scores = np.bincount(owner_nc[mask], weights=sq_weights, minlength=n_total)
        drop_field = keep[int(np.argmin(field_scores[keep]))]
        keep.remove(drop_field)
    return np.asarray(keep, dtype=int)


def select_sfs(
    train_df: pd.DataFrame,
    schema: TabularCohortSchema = CANONICAL_68_FIELDS,
    *,
    budget_k: int = 32,
    inner_splits: int = 3,
    inner_seed: int = 721,
) -> np.ndarray:
    """Greedy sequential forward selection maximizing 3-fold inner grouped macro F1."""
    y = train_df[schema.label_col].to_numpy(dtype=int)
    groups = train_df[schema.group_col].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=inner_seed)

    inner_folds = []
    all_ids = np.arange(len(schema.fields), dtype=int)
    for tr_idx, val_idx in splitter.split(train_df, y, groups):
        enc = MultiChannelFieldEncoder(schema)
        tr_enc = enc.fit_encode(train_df.iloc[tr_idx])
        x_val, _ = enc.transform_subset(train_df.iloc[val_idx], all_ids)
        inner_folds.append((tr_enc.x, x_val, tr_enc.owner, tr_enc.y, y[val_idx]))

    valid = list(range(len(schema.fields)))
    chosen: list[int] = []
    for _ in range(min(budget_k, len(valid))):
        rest = [j for j in valid if j not in chosen]
        cand_scores = np.zeros(len(rest), dtype=float)
        for r_pos, cand in enumerate(rest):
            trial_fields = [*chosen, cand]
            fold_f1s = []
            for x_tr, x_val, owner, y_tr, y_val in inner_folds:
                mask = np.isin(owner, trial_fields)
                pred = make_common_ovo_svm(1.0).fit(x_tr[:, mask], y_tr).predict(x_val[:, mask])
                cm = np.bincount(3 * y_val + pred, minlength=9).reshape(3, 3)
                fold_f1s.append(compute_confusion_metrics(cm)["macro_f1"])
            cand_scores[r_pos] = float(np.mean(fold_f1s))
        chosen.append(rest[int(np.argmax(cand_scores))])
    return np.asarray(chosen, dtype=int)


def select_stabl(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    n_bootstraps: int = 100,
    n_penalties: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Field-adapted Stabl ranking fields by maximum selection frequency across penalties and channels."""
    x_nc, owner_nc = prefilter_nonconstant_channels(encoded)
    y = encoded.y
    n_samples, n_channels = x_nc.shape
    c_grid = np.linspace(0.01, 1.0, n_penalties)
    freq = np.zeros((n_channels, len(c_grid)), dtype=float)
    rng = np.random.RandomState(seed)
    n_sub = max(6, n_samples // 2)

    for b in range(n_bootstraps):
        sub_seed = int(rng.randint(0, 2**31 - 1))
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=sub_seed)
        sub_idx = next(splitter.split(np.zeros((n_samples, 1)), y))[0]
        x_sub = x_nc[sub_idx]
        y_sub = y[sub_idx]
        # Permuted artificial noise controls matched 1:1 in width
        x_noise = np.column_stack([x_sub[rng.permutation(len(x_sub)), j] for j in range(n_channels)])
        x_aug = np.hstack([x_sub, x_noise])

        l1_kw = (
            {"l1_ratio": 1.0}
            if tuple(int(v) for v in sklearn.__version__.split(".")[:2] if v.isdigit()) >= (1, 8)
            else {"penalty": "l1"}
        )
        for p_idx, c_val in enumerate(c_grid):
            coefs = []
            for cls in range(3):
                clf = LogisticRegression(
                    C=float(c_val),
                    **l1_kw,
                    solver="liblinear",
                    class_weight="balanced",
                    max_iter=100000,
                    random_state=42,
                ).fit(x_aug, (y_sub == cls).astype(int))
                coefs.append(clf.coef_[0, :n_channels])
            active = np.max(np.abs(np.vstack(coefs)), axis=0) > 1e-5
            freq[:, p_idx] += active.astype(float) / float(n_bootstraps)

    channel_max = freq.max(axis=1)
    pairs = [(int(fid), float(channel_max[owner_nc == fid].max())) for fid in np.unique(owner_nc)]
    pairs.sort(key=lambda item: (-item[1], item[0]))
    return np.asarray([fid for fid, _ in pairs[:budget_k]], dtype=int)


def select_siofs(
    encoded: EncodedFold,
    *,
    budget_k: int = 32,
    alpha: float = 0.5,
    k_neighbors: int = 3,
    matlab_siofs_dir: str | Path | None = None,
) -> np.ndarray:
    """Field-adapted SIOFS using upstream MATLAB bridge when provided or pure-Python outlier fallback."""
    x_nc, owner_nc = prefilter_nonconstant_channels(encoded)
    if matlab_siofs_dir is not None:
        siofs_dir = Path(matlab_siofs_dir).resolve()
        bridge_dir = Path(__file__).resolve().parent / "matlab"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            savemat(tmp_path / "fold.input.mat", {"x": x_nc, "y": encoded.y.astype(float).reshape(-1, 1)})
            cmd = (
                f"addpath('{siofs_dir.as_posix()}'); "
                f"addpath('{bridge_dir.as_posix()}'); "
                f"b1_siofs('{tmp_path.as_posix()}')"
            )
            subprocess.run(["matlab", "-batch", cmd], check=True)
            raw_scores = loadmat(tmp_path / "fold.scores.mat")["scores"].ravel()
    else:
        # Pure-Python stray-intrusive outlier score fallback when MATLAB is unavailable
        n_channels = x_nc.shape[1]
        raw_scores = np.zeros(n_channels, dtype=float)
        k_eff = max(1, min(k_neighbors, len(x_nc) - 2))
        nn = NearestNeighbors(n_neighbors=k_eff + 1).fit(x_nc)
        _, nbrs = nn.kneighbors(x_nc)
        nbr_labels = encoded.y[nbrs[:, 1:]]
        intrusive = (nbr_labels != encoded.y[:, None]).mean(axis=1)
        for col in range(n_channels):
            vals = x_nc[:, col : col + 1]
            d_same = []
            d_diff = []
            for cls in range(3):
                c_mask = encoded.y == cls
                if c_mask.sum() > 1 and (~c_mask).sum() > 0:
                    w = 1.0 + alpha * intrusive[c_mask]
                    d_same.append(float((cdist(vals[c_mask], vals[c_mask]).mean(axis=1) * w).mean()))
                    d_diff.append(float(cdist(vals[c_mask], vals[~c_mask]).mean()))
            raw_scores[col] = np.mean(d_same) / max(1e-12, np.mean(d_diff))

    frac_ranks = rankdata(raw_scores, method="average") / float(len(raw_scores))
    pairs = [(int(fid), float(frac_ranks[owner_nc == fid].mean())) for fid in np.unique(owner_nc)]
    pairs.sort(key=lambda item: (item[1], item[0]))
    return np.asarray([fid for fid, _ in pairs[:budget_k]], dtype=int)
