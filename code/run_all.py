#!/usr/bin/env python3
"""Run the complete documented READMIT-30 reference workflow."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
BASE = CODE.parent


def run(*args: str) -> None:
    command = [sys.executable, str(CODE / args[0]), *args[1:]]
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=BASE)


if __name__ == "__main__":
    run("train_baseline.py", "--data-dir", "data", "--output-dir", "outputs", "--n-jobs", "4")
    run("evaluate.py", "--data-dir", "data", "--output-dir", "outputs", "--bootstrap", "1000")
    run("audit_leakage.py")
    run("make_submission_artifacts.py", "--data-dir", "data", "--output-dir", "outputs")
    run("validate_outputs.py", "--data-dir", "data", "--output-dir", "outputs")
