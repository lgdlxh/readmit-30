#!/usr/bin/env python3
"""Create the graded top-K list and a reproducible run manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn

from preprocessing import CAPACITY_RATE, RANDOM_STATE

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = BASE_DIR / "data"
DEFAULT_OUT = BASE_DIR / "outputs"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out: Path = args.output_dir
    data: Path = args.data_dir
    pred_path = out / "predictions.csv"
    if not pred_path.exists():
        pred_path = out / "submission.csv"
    pred = pd.read_csv(pred_path, dtype={"case_id": str})
    test = pd.read_csv(data / "test_features.csv", dtype={"case_id": str}, usecols=["case_id"])
    assert len(pred) == len(test) == 20076
    assert set(pred.case_id) == set(test.case_id) and pred.case_id.is_unique
    assert set(pred.columns) == {"case_id", "risk_score"}
    k = math.ceil(CAPACITY_RATE * len(pred))
    # Descending risk, ascending case_id on ties, independent of input row order.
    ranked = pred.sort_values(["risk_score", "case_id"], ascending=[False, True], kind="mergesort").head(k).copy()
    ranked.insert(0, "rank", np.arange(1, k + 1))
    ranked.to_csv(out / "triage_topK.csv", index=False)
    if pred_path.name != "predictions.csv":
        pred.to_csv(out / "predictions.csv", index=False)

    summary = json.loads((out / "training_summary.json").read_text(encoding="utf-8"))
    outputs = [
        "predictions.csv", "triage_topK.csv", "metrics.json", "metrics_summary.csv",
        "bootstrap_intervals.csv", "calibration_bins.csv", "subgroup_metrics.csv",
        "training_summary.json", "feature_importance.csv", "leakage_audit.json",
        "predictions_logistic.csv", "predictions_prior_inpatient.csv",
    ]
    output_hashes = {name: sha256_file(out / name) for name in outputs if (out / name).exists()}
    input_names = [
        "train.csv", "validation.csv", "test_features.csv", "train_audit_attributes.csv",
        "validation_audit_attributes.csv", "evaluation_only/test_labels.csv",
    ]
    manifest = {
        "task_id": "READMIT-30",
        "dataset_version": "1.0",
        "artifact_version": "1.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": "python code/train_baseline.py --data-dir data --output-dir outputs --n-jobs 4 && python code/evaluate.py --data-dir data --output-dir outputs --bootstrap 1000 && python code/audit_leakage.py && python code/make_submission_artifacts.py --data-dir data --output-dir outputs && python code/validate_outputs.py",
        "blind_evaluation_command": "python code/train_baseline.py --data-dir data_public --output-dir outputs_blind --n-jobs 4",
        "random_seeds": {"training": int(summary["random_state"]), "bootstrap": 20261220, "split": "SHA-256 salt in dataset package"},
        "library_versions": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__, "joblib": joblib.__version__,
        },
        "features_used": summary["features"]["active_model_features"],
        "protected_attributes_excluded": summary["features"]["excluded_protected_audit_only"],
        "runtime_seconds": {"training_total_reference_run": summary["total_seconds"], "lightgbm_inner_probe_and_refit": summary["lightgbm"]["fit_seconds_including_probe"], "logistic_fit": summary["logistic"]["fit_seconds"]},
        "input_sha256": {name: sha256_file(data / name) for name in input_names if (data / name).exists()},
        "output_sha256": output_hashes,
        "notes": [
            "The main model does not read test labels; calibration uses validation only.",
            "audit_leakage.py is a post-hoc diagnostic and is not used to select the reported model.",
            "Metrics are evaluated on the 20,076 held-out encounters from 13,998 patient groups not seen in training or validation.",
        ],
    }
    write_json(out / "run_manifest.json", manifest)
    print(json.dumps({"k": k, "topK_head": ranked.head(3).to_dict("records"), "outputs_hashed": len(output_hashes)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
