#!/usr/bin/env python3
"""Fail-fast acceptance checks for the READMIT-30 baseline deliverables."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from preprocessing import CAPACITY_RATE

BASE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=BASE / "data")
ap.add_argument("--output-dir", type=Path, default=BASE / "outputs")
args = ap.parse_args()
DATA, OUT = args.data_dir, args.output_dir


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


train = pd.read_csv(DATA / "train.csv", nrows=2)
validation = pd.read_csv(DATA / "validation.csv", nrows=2)
test = pd.read_csv(DATA / "test_features.csv")
labels = pd.read_csv(DATA / "evaluation_only" / "test_labels.csv")
train_full = pd.read_csv(DATA / "train.csv", usecols=["case_id", "group_id", "readmit_30d"])
valid_full = pd.read_csv(DATA / "validation.csv", usecols=["case_id", "group_id", "readmit_30d"])

assert_true(len(train_full) == 59441 and len(valid_full) == 19826 and len(test) == 20076, "unexpected row counts")
assert_true(len(labels) == len(test) == 20076, "labels must cover test")
assert_true(test.case_id.is_unique and labels.case_id.is_unique, "case_id not unique")
assert_true(set(test.columns) == set(train.columns) - {"group_id", "readmit_30d"}, "test columns must equal allowed feature columns plus case_id")
assert_true(not ({"readmit_30d", "group_id", "race", "gender", "age", "patient_nbr", "encounter_id"} & set(test.columns)), "forbidden columns in test_features")
assert_true(len(set(train_full.group_id) & set(valid_full.group_id)) == 0, "train/validation patient overlap")
assert_true(len(set(train_full.group_id) & set(labels.group_id)) == 0, "train/test patient overlap")
assert_true(len(set(valid_full.group_id) & set(labels.group_id)) == 0, "validation/test patient overlap")
assert_true(set(test.case_id) == set(labels.case_id), "test/label case_id mismatch")

pred = pd.read_csv(OUT / "predictions.csv", dtype={"case_id": str})
assert_true(list(pred.columns) == ["case_id", "risk_score"], "predictions columns")
assert_true(len(pred) == 20076 and pred.case_id.is_unique, "predictions row coverage")
assert_true(set(pred.case_id) == set(test.case_id), "predictions case_id coverage")
assert_true(np.isfinite(pred.risk_score).all() and ((pred.risk_score >= 0) & (pred.risk_score <= 1)).all(), "risk_score must be finite in [0,1]")

k = math.ceil(CAPACITY_RATE * len(pred))
top = pd.read_csv(OUT / "triage_topK.csv", dtype={"case_id": str})
assert_true(list(top.columns) == ["rank", "case_id", "risk_score"], "triage_topK columns")
assert_true(len(top) == k == 2008 and top["rank"].tolist() == list(range(1, k + 1)), "triage_topK ranks/count")
expected = pred.sort_values(["risk_score", "case_id"], ascending=[False, True], kind="mergesort").head(k).reset_index(drop=True)
assert_true(top.case_id.tolist() == expected.case_id.tolist(), "triage_topK order mismatch")
assert_true(np.allclose(top.risk_score.to_numpy(), expected.risk_score.to_numpy(), atol=1e-15), "triage_topK scores mismatch")

joined = labels.merge(pred, on="case_id", validate="one_to_one").sort_values("case_id").reset_index(drop=True)
y = joined.readmit_30d.to_numpy(dtype=int)
p = joined.risk_score.to_numpy(dtype=float)
metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
main = metrics["models"]["lgbm_calibrated_main"]
assert_true(abs(main["auprc_average_precision"] - average_precision_score(y, p)) < 1e-10, "AUPRC mismatch vs stored metrics")
assert_true(abs(main["auroc"] - roc_auc_score(y, p)) < 1e-10, "AUROC mismatch vs stored metrics")
assert_true(abs(main["brier"] - brier_score_loss(y, p)) < 1e-10, "Brier mismatch vs stored metrics")
assert_true(main["k"] == k == 2008, "capacity K mismatch")
tp = int(top.merge(labels[["case_id", "readmit_30d"]], on="case_id", validate="one_to_one").readmit_30d.sum())
assert_true(main["true_positives"] == tp == 524, f"TP mismatch: {tp}")
assert_true(abs(main["recall_at_k"] - tp / y.sum()) < 1e-12, "Recall@K mismatch")
assert_true(abs(main["precision_at_k"] - tp / k) < 1e-12, "Precision@K mismatch")

summary = json.loads((OUT / "training_summary.json").read_text(encoding="utf-8"))
used = set(summary["features"]["active_model_features"])
assert_true(len(used) == 42 and not (used & {"race", "gender", "age", "case_id", "group_id", "encounter_id", "patient_nbr"}), "forbidden feature used")
assert_true(len(metrics["models"]["lgbm_calibrated_main"]["bootstrap"]["ci95"]) == 6, "bootstrap intervals missing")
assert_true(len(pd.read_csv(OUT / "subgroup_metrics.csv")) >= 15, "subgroup table missing")

manifest = json.loads((OUT / "run_manifest.json").read_text(encoding="utf-8"))
for name, expected_hash in manifest["output_sha256"].items():
    assert_true(sha(OUT / name) == expected_hash, f"hash mismatch for {name}")
assert_true("test_labels.csv" not in " ".join(summary["features"]["active_model_features"]), "sanity")
assert_true(len(metrics["models"]) >= 3, "comparison baselines missing")
assert_true((OUT / "leakage_audit.json").exists(), "leakage audit missing")
print(json.dumps({
    "status": "PASS",
    "rows": {"train": len(train_full), "validation": len(valid_full), "test": len(test)},
    "patients_by_split": {"train": int(train_full.group_id.nunique()), "validation": int(valid_full.group_id.nunique()), "test": int(labels.group_id.nunique())},
    "patient_overlap": 0,
    "features_used": len(used),
    "predictions": len(pred),
    "top_k": k,
    "true_positives_at_k": tp,
    "auprc": main["auprc_average_precision"],
    "recall_at_k": main["recall_at_k"],
    "brier_skill_score": main["brier_skill_score_vs_prevalence"],
    "manifest_hashes_verified": len(manifest["output_sha256"]),
}, ensure_ascii=False, indent=2))
