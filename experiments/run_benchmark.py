"""Unified CLI runner for the full CKFS-HDF experimental benchmark.

Supports either:
- ``--csv <local_private_data.csv>`` for authorized local clinical datasets (never committed), or
- ``--synthetic`` for zero-data reproducible benchmarking out of the box.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ckfs_hdf.data.schema import CANONICAL_68_FIELDS, load_tabular_csv
from ckfs_hdf.data.synthetic import make_synthetic_cohort
from ckfs_hdf.evaluation.cross_validation import (
    PRIMARY_SEEDS,
    run_ablation_suite,
    run_baseline_comparison,
    run_parameter_sweeps,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CKFS-HDF grouped CV benchmark and ablation suite.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="Path to local CSV matching the 68-field or custom schema.")
    source.add_argument("--synthetic", action="store_true", help="Run on deterministic synthetic multi-channel data.")
    parser.add_argument("--n-samples", type=int, default=240, help="Synthetic sample count when --synthetic is set.")
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 6), help="Number of grouped 5-fold repeats.")
    parser.add_argument("--budget-k", type=int, default=32, help="Shared original-field budget K.")
    parser.add_argument("--include-neural", action="store_true", help="Include PyTorch neural/soft-tree baselines.")
    parser.add_argument("--skip-sfs", action="store_true", help="Skip inner-CV SFS wrapper for fast smoke runs.")
    parser.add_argument("--auto-link-profiles", action="store_true", help="Link duplicate/near-duplicate lab panels.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/run_output"), help="Directory for summary CSVs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = PRIMARY_SEEDS[: args.repeats]

    if args.synthetic:
        df = make_synthetic_cohort(n_samples=args.n_samples, seed=202601)
        schema = CANONICAL_68_FIELDS
    else:
        df, schema = load_tabular_csv(args.csv, schema=None, auto_link_profiles=args.auto_link_profiles)

    classical_list = ["mRMR-MID", "SVM-RFE", "Stabl", "SIOFS"]
    if not args.skip_sfs:
        classical_list.insert(1, "SFS")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Running pipeline comparison ({len(seeds)}x5 grouped CV, K={args.budget_k})...")
    pipelines_df = run_baseline_comparison(
        df,
        schema,
        selectors=classical_list,
        include_neural=args.include_neural,
        include_diagnostics=True,
        budget_k=args.budget_k,
        split_seeds=seeds,
    )
    pipelines_df.to_csv(args.out_dir / "pipelines_summary.csv", index=False)
    print(pipelines_df.to_string(index=False))

    print("\n[2/3] Running 14 paired component ablations (S01-F06)...")
    ablations_df = run_ablation_suite(
        df,
        schema,
        split_seeds=seeds,
        budget_k=args.budget_k,
        n_bootstrap=2000,
        n_exchange=10000,
    )
    ablations_df.to_csv(args.out_dir / "ablations_summary.csv", index=False)
    print(ablations_df[["id", "description", "delta_macro_f1_pp", "macro_f1_holm_p", "changed"]].to_string(index=False))

    print("\n[3/3] Running field-budget and parameter sensitivity sweeps...")
    sweeps_df = run_parameter_sweeps(df, schema, split_seeds=seeds)
    sweeps_df.to_csv(args.out_dir / "parameter_sweeps.csv", index=False)
    print(f"\nAll summary tables written to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
