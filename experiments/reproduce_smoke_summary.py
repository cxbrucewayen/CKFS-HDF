"""Deterministic synthetic smoke reproduction and frozen expectation check."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ckfs_hdf.core.classifier import CKFSHDFConfig
from ckfs_hdf.data.schema import CANONICAL_68_FIELDS
from ckfs_hdf.data.synthetic import make_synthetic_cohort
from ckfs_hdf.evaluation.cross_validation import run_ablation_suite, run_grouped_cv

SUMMARY_DIR = Path(__file__).resolve().parents[1] / "results" / "summary"
EXPECTED_PATH = SUMMARY_DIR / "smoke_expected.csv"
REPRODUCED_PATH = SUMMARY_DIR / "smoke_reproduced.csv"


def compute_smoke_table() -> pd.DataFrame:
    df = make_synthetic_cohort(n_samples=150, seed=202601)
    seeds = (355101, 355102)
    base = run_grouped_cv(
        df,
        CKFSHDFConfig(budget_k=24, n_trees_l=32),
        CANONICAL_68_FIELDS,
        split_seeds=seeds,
        n_splits=5,
    )
    abl = run_ablation_suite(
        df,
        CANONICAL_68_FIELDS,
        ablation_ids=("S01", "S04", "W02", "V01", "F01", "F03", "F06"),
        split_seeds=seeds,
        n_splits=5,
        budget_k=24,
        n_bootstrap=500,
        n_exchange=2000,
    )
    rows = [
        {
            "item": "CKFS-HDF_K24",
            "macro_f1": round(base.mean_metrics["macro_f1"], 6),
            "accuracy": round(base.mean_metrics["accuracy"], 6),
            "jaccard": round(float(base.stability["jaccard"]), 6),
            "changed": 0,
        }
    ]
    for rec in abl.to_dict("records"):
        rows.append(
            {
                "item": f"ABL_{rec['id']}",
                "macro_f1": round(float(rec["right_macro_f1"]), 6),
                "accuracy": round(float(rec["delta_macro_f1_pp"]), 6),
                "jaccard": round(float(rec["macro_f1_unadj_p"]), 6),
                "changed": int(rec["changed"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify deterministic synthetic smoke summary.")
    parser.add_argument("--write-expected", action="store_true", help="Initialize smoke_expected.csv.")
    parser.add_argument("--check", action="store_true", help="Verify exact match against smoke_expected.csv.")
    args = parser.parse_args()

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    table = compute_smoke_table()
    if args.write_expected:
        table.to_csv(EXPECTED_PATH, index=False)
        print(f"Wrote {EXPECTED_PATH}")
        return

    table.to_csv(REPRODUCED_PATH, index=False)
    if args.check:
        if not EXPECTED_PATH.exists():
            raise FileNotFoundError(f"Missing frozen {EXPECTED_PATH}")
        expected = pd.read_csv(EXPECTED_PATH)
        if list(expected.columns) != list(table.columns) or len(expected) != len(table):
            raise AssertionError("Smoke schema or row count mismatch.")
        if list(expected["item"]) != list(table["item"]):
            raise AssertionError("Smoke item order mismatch.")
        for col in ("macro_f1", "accuracy", "jaccard", "changed"):
            np.testing.assert_allclose(table[col].to_numpy(), expected[col].to_numpy(), rtol=0.0, atol=1e-6)
        print("Smoke check PASSED: reproduced table matches frozen smoke_expected.csv.")


if __name__ == "__main__":
    main()
