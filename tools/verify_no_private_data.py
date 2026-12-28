"""Automated zero-private-data and zero-PHI guard for the open-source CKFS-HDF repository."""

from __future__ import annotations

from pathlib import Path
import re
import sys

FORBIDDEN_EXTENSIONS = {
    ".xlsx",
    ".xls",
    ".npz",
    ".pkl",
    ".pickle",
    ".mat",
    ".parquet",
    ".h5",
    ".hdf5",
    ".feather",
    ".tar",
    ".zip",
}

FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"正常人771"),
    re.compile(r"直肠息肉319"),
    re.compile(r"直肠癌787"),
    re.compile(r"病人性别"),
    re.compile(r"flowcopilot"),
    re.compile(r"cxbatman", re.IGNORECASE),
    re.compile(r"D:\\vscode", re.IGNORECASE),
    re.compile(r"454dd645d6b09d091410f1a87eb937c703fb5dabb10f5e787a0f9bdada6dd192"),
)

ALLOWED_CSV_FILES = {
    "results/summary/smoke_expected.csv",
    "results/summary/smoke_reproduced.csv",
}


def scan_repository(repo_root: Path) -> list[str]:
    violations: list[str] = []
    self_rel = "tools/verify_no_private_data.py"

    for path in repo_root.rglob("*"):
        if path.is_dir():
            if path.name in {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}:
                continue
            continue
        rel = path.relative_to(repo_root).as_posix()
        if any(part in {".git", "__pycache__", ".pytest_cache", ".venv", "venv"} for part in path.parts):
            continue

        if path.suffix.lower() in FORBIDDEN_EXTENSIONS:
            violations.append(f"Forbidden binary/data file extension: {rel}")
            continue

        if path.suffix.lower() in {".csv", ".tsv"} and rel not in ALLOWED_CSV_FILES:
            violations.append(f"Unapproved tabular data file in repository: {rel}")
            continue

        if rel == self_rel:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            violations.append(f"Unexpected non-UTF8 binary file in repository: {rel}")
            continue

        for pat in FORBIDDEN_TEXT_PATTERNS:
            if pat.search(text):
                violations.append(f"Forbidden private/clinical identifier '{pat.pattern}' found in {rel}")

    return violations


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    issues = scan_repository(repo_root)
    if issues:
        for item in issues:
            print(f"[PRIVACY VIOLATION] {item}", file=sys.stderr)
        return 1
    print("Privacy audit PASSED: 0 clinical data files, 0 raw binary caches, and 0 local/PHI identifiers found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
