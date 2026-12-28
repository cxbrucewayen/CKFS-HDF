# CKFS-HDF: Kernel Feature Selection and Rank-Augmented SVMs for Multiclass Tabular Classification

This repository provides the official open-source reference implementation and reproducible experimental framework for **Class-Aware Kernel Feature Selection with Heterogeneous Decision Fusion (`CKFS-HDF`)**, accompanying the manuscript:

> *Kernel Feature Selection and Rank-Augmented SVMs for Rectal Lesion Classification*

## Data Privacy and Scope Boundary

- **100% Open Experimental Framework**: Includes the complete `CKFS-HDF` estimator, multi-channel field-level encoder, laboratory profile-matching grouper, all **14 paired component ablations** (`S01`–`S04`, `W01`–`W02`, `V01`–`V02`, `F01`–`F06`), all **10 field-adapted feature selection baselines** (`mRMR-MID`, `SFS`, `SVM-RFE`, `Stabl`, `SIOFS`, `LassoNet`, `STG`, `SAND`, `Skinny Trees`, `GradEnFS`), post-hoc common-classifier and missingness diagnostic controls, selection-stability estimators (`Jaccard`, `Kuncheva`, `Nogueira`), and the group-synchronized bootstrap and label-exchange Holm inference engine.
- **Zero Private Clinical Data**: Clinical development records, hospital workbooks, per-record fold assignments, and patient-level predictions are **not** redistributed due to patient privacy and institutional data-governance restrictions.
- **Runnable Out of the Box**: A deterministic synthetic multi-channel 68-field generator (`ckfs_hdf.data.synthetic.make_synthetic_cohort`) reproduces skewed concentrations, age confounding, informative missingness, multi-level categorical assays, and profile duplicate groups so every pipeline, unit test, and statistical test runs immediately after cloning.

---

## Algorithmic Highlights

1. **Single-Pass Whole-Field Balanced Kernel Deletion ($O(n^2(D+P))$)**:
   - Encodes numerical fields into `[imputed_value, missing_flag]` and categorical fields into observed-level indicators, variance-balancing each field block by $1/\sqrt{\max(1, d_j)}$ so multi-channel assays do not gain artificial leverage.
   - Evaluates whole-field deletions at a fixed global radial basis function (RBF) bandwidth $\gamma_{\mathrm{sel}}$ against class-balanced opposing mixtures ($\alpha_{ci} = 1/n_c$ for $y_i = c$ and $-1/(2n_{y_i})$ for $y_i \ne c$), satisfying the exact pre-normalization identity $\sum_{c=0}^{2} R_{cj} = \frac{3}{4}\sum_{0 \le c < h \le 2} R^{\mathrm{pair}}_{ch,j}$.
2. **Mean-Preserving Class-Specific Metric Weighting**:
   - Re-ranks the shared $K$-field panel within each class to assign positive relative distance weights $V_{cj} > 0$ satisfying $\frac{1}{3}\sum_{c=0}^{2} V_{cj} = 1$ for every selected field prior to class-specific RBF kernel scaling.
3. **Dual-View Empirical-Rank Augmentation & Margin-Preserving Gated Fusion**:
   - Pairs standardized values with smoothed training-fold empirical ranks $r(t) = (L(t) + E(t)/2 + 1/2)/(n+1)$ across unadjusted and centered-age-residualized views.
   - Fuses three RKHS-norm-normalized one-versus-rest (OVR) SVM geometric margins with two view-specific extremely randomized tree ensembles (`ExtraTrees`) via an agreement-and-entropy gate governed by the analytical margin-preservation bound $2g > \sqrt{2}\,q$.

---

## Installation and Verification

Python 3.10+ is supported. From the repository root on Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --no-deps --no-build-isolation -e .

# Optional: install PyTorch to run the 5 neural / soft-tree baseline selectors
.venv\Scripts\python -m pip install -r requirements-baselines.txt

# Run automated privacy check, unit tests, quickstart, and deterministic smoke verification
.venv\Scripts\python tools\verify_no_private_data.py
.venv\Scripts\python -m pytest -q
.venv\Scripts\python examples\minimal.py
.venv\Scripts\python -m experiments.reproduce_smoke_summary --check
```

On Linux / macOS, replace `.venv\Scripts\python` with `.venv/bin/python`.

---

## Minimal Python API

```python
from ckfs_hdf import CKFSHDFClassifier, CKFSHDFConfig, make_synthetic_cohort

df = make_synthetic_cohort(n_samples=240, seed=202601)
train_df, test_df = df.iloc[:190], df.iloc[190:]

clf = CKFSHDFClassifier(CKFSHDFConfig(budget_k=32, amplitude_a=0.25, n_trees_l=48))
clf.fit(train_df)

predictions = clf.predict(test_df.drop(columns=["label", "group_id"]))
diagnostics = clf.decision_diagnostics(test_df.drop(columns=["label", "group_id"]))
print("Selected field indices:", clf.selected_field_ids_)
print("Predicted classes:", predictions[:10])
```

---

## Running Full Benchmarks (Synthetic or Private Local CSV)

### 1. Synthetic Benchmark (Zero Private Data Required)

```bash
python -m experiments.run_benchmark --synthetic --n-samples 240 --repeats 3 --skip-sfs --out-dir results/synthetic_demo
# Add --include-neural when PyTorch is installed to include LassoNet, STG, SAND, Skinny Trees, and GradEnFS
```

### 2. Authorized Local Clinical Dataset (`--csv`)

Prepare a local CSV file (placed **outside** the repository or under git-ignored `data/`) containing the 68 fields listed in [`configs/field_schema_68.json`](configs/field_schema_68.json) (or any custom tabular feature columns), an integer `label` column in `{0, 1, 2}`, and an optional `group_id` column (or pass `--auto-link-profiles` to run the $10^{-10}$ panel-matching grouper automatically):

```bash
python -m experiments.run_benchmark \
  --csv /path/to/local_private_cohort.csv \
  --auto-link-profiles \
  --repeats 5 \
  --budget-k 32 \
  --include-neural \
  --out-dir results/local_benchmark
```

---

## Repository Layout

- `ckfs_hdf/data/`: 68-field schema contract, WBC differential alignment & $10^{-10}$ panel profile grouper, fold-internal multi-channel encoder, and deterministic synthetic data generator.
- `ckfs_hdf/core/`: Single-pass whole-field balanced kernel deletion (`Eqs. 1–5`), directional metric weights & dual-view empirical ranks (`Eqs. 6–8`), `CKFSHDFClassifier` (`Eqs. 9–13`, `Eq. S6`), and all 14 ablation specs (`S01`–`F06`).
- `ckfs_hdf/baselines/`: Common $C=1$ OVO RBF SVM comparator, post-hoc diagnostic controls (`All68`, `No_sex_67`, `CKFS32_common_SVC`, `Missing_only`, `No_sex_without_stool_CEA`), classical/statistical selectors (`mRMR-MID`, `SFS`, `SVM-RFE`, `Stabl`, `SIOFS` MATLAB bridge + Python fallback), and PyTorch grouped selectors (`LassoNet`, `STG`, `SAND`, `Skinny Trees`, `GradEnFS`).
- `ckfs_hdf/evaluation/`: Repeat-pooled confusion metrics (`Eq. S7`), Jaccard/Kuncheva/Nogueira stability estimators, 10,000-draw group multinomial bootstrap, 1,000,000-draw sparse group-exchange randomization, Holm multiplicity adjustment, and $5\times 5$ grouped CV orchestrators.
- `configs/`: Locked default hyperparameters, $5\times 5$ evaluation protocol, and 68-field structural schema.
- `experiments/`: End-to-end benchmark CLI and deterministic smoke verifier.
- `examples/`: Minimal executable API script.
- `tools/`: Automated zero-private-data / zero-PHI repository scanner.
- `tests/`: Comprehensive `pytest` suite covering algebraic identities, zero-leakage fold isolation, all 14 ablations, all 10 baselines, statistical inference, and privacy enforcement.

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency licenses and baseline attributions.
