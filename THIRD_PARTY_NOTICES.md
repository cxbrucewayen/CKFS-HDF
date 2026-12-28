# Third-Party Notices and Data Boundary

## 1. Clinical Data Exclusion Policy

This repository releases **only the algorithmic implementation and experimental evaluation framework** for Class-Aware Kernel Feature Selection with Heterogeneous Decision Fusion (`CKFS-HDF`).
**No clinical records, patient-level measurements, hospital workbooks, fold membership rosters, or out-of-fold patient predictions are included or redistributed.**
All unit tests, quickstart examples, and smoke checks operate exclusively on synthetic tabular data generated on the fly by `ckfs_hdf.data.synthetic`.

## 2. Core Scientific Dependencies

- **NumPy** (`numpy`, BSD-3-Clause)
- **SciPy** (`scipy`, BSD-3-Clause)
- **pandas** (`pandas`, BSD-3-Clause)
- **scikit-learn** (`scikit-learn`, BSD-3-Clause)
- **PyTorch** (`torch`, BSD-3-Clause, optional for differentiable neural/soft-tree baselines)

## 3. Field-Adapted Baseline Attribution

`ckfs_hdf/baselines/` provides whole-field fixed-budget adaptations of ten published feature selection methods for reproducible benchmarking under multi-channel tabular encodings:

1. **mRMR-MID**: Peng, Long, and Ding, *IEEE TPAMI*, 27(8):1226-1238, 2005.
2. **SFS**: Whitney, *IEEE Trans. Comput.*, C-20(9):1100-1103, 1971.
3. **SVM-RFE**: Guyon, Weston, Barnhill, and Vapnik, *Machine Learning*, 46(1-3):389-422, 2002.
4. **Stabl**: Hedou et al., *Nature Biotechnology*, 42(10):1581-1593, 2024 (adapted to fixed-budget field-level maximum stability ranking).
5. **SIOFS**: Yuan et al., *Proc. 42nd ICML* (PMLR v267), pp. 73683-73700, 2025. An optional MATLAB batch bridge (`ckfs_hdf/baselines/matlab/b1_siofs.m`) interfaces with an external installation of upstream `SIOFS.m` (not redistributed here); a pure-Python local-density outlier ranking adapter is also provided for MATLAB-free synthetic benchmarking.
6. **LassoNet**: Lemhadri, Ruan, and Tibshirani, *Proc. 24th AISTATS* (PMLR v130), pp. 10-18, 2021 (hierarchical group proximal operator adapted from MIT-licensed `lasso-net`).
7. **STG**: Yamada, Lindenbaum, Negahban, and Kluger, *Proc. 37th ICML* (PMLR v119), pp. 10648-10659, 2020 (field-shared Gaussian stochastic gate adapted from MIT-licensed `runopti/stg`).
8. **SAND**: Pad et al., *Proc. 42nd ICML* (PMLR v267), pp. 47443-47455, 2025.
9. **Skinny Trees**: Ibrahim, Behdin, and Mazumder, *Proc. 27th AISTATS* (PMLR v238), pp. 2863-2871, 2024.
10. **GradEnFS**: Liu et al., *Proc. 27th AISTATS* (PMLR v238), pp. 3952-3960, 2024.
