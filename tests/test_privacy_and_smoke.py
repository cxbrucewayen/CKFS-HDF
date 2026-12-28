"""Unit tests enforcing zero private data leakage and deterministic smoke reproducibility."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repository_contains_zero_private_clinical_data() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "verify_no_private_data.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Privacy scan failed:\n{proc.stdout}\n{proc.stderr}"


def test_deterministic_smoke_summary_matches_expected() -> None:
    expected_csv = REPO_ROOT / "results" / "summary" / "smoke_expected.csv"
    assert expected_csv.exists(), "Frozen smoke_expected.csv must exist."
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.reproduce_smoke_summary", "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Smoke reproduction check failed:\n{proc.stdout}\n{proc.stderr}"
