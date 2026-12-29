#!/usr/bin/env python3
"""Post-hoc audit: what does a naive encounter-level split allow?

This script is NOT used to select or tune the reported baseline. It refits the same
LightGBM configuration once under an encounter-random split and compares the
held-out behaviour with the pre-specified patient-grouped benchmark split.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import core_metrics
from preprocessing import NUMERIC_FEATURES, RANDOM_STATE, category_levels, load_labels, load_split, to_lgbm_frame

BASE_DIR = Path(__file__).resolve().parents[1]
DATA = BASE_DIR / "data"
OUT = BASE_DIR / "outputs"
SEED = RANDOM_STATE


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    train = load_split(DATA, "train")
    valid = load_split(DATA, "validation")
    test = load_split(DATA, "test_features")
    labels = load_labels(DATA)
    test = test.merge(labels[["case_id", "group_id", "readmit_30d"]], on="case_id", validate="one_to_one")
    assert len(test) == len(labels)
    all_df = pd.concat([train, valid, test], ignore_index=True)
    assert len(all_df) == 99343
    assert all_df.case_id.is_unique

    categorical = [c for c in train.columns if c not in {"case_id", "group_id", "readmit_30d"}]
    categorical = [c for c in categorical if c not in NUMERIC_FEATURES and c not in {"examide", "citoglipton"}]

    # Naive alternative: randomly split encounters, ignoring that patients repeat.
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(all_df))
    n_train = int(0.60 * len(all_df))
    n_valid = int(0.20 * len(all_df))
    idx_tr, idx_va, idx_te = perm[:n_train], perm[n_train:n_train + n_valid], perm[n_train + n_valid:]
    naive_train, naive_valid, naive_test = (
        all_df.iloc[np.sort(idx_tr)].reset_index(drop=True),
        all_df.iloc[np.sort(idx_va)].reset_index(drop=True),
        all_df.iloc[np.sort(idx_te)].reset_index(drop=True),
    )
    assert len(set(naive_train.case_id) & set(naive_test.case_id)) == 0
    seen_mask = naive_test.group_id.isin(set(naive_train.group_id))
    seen_events = naive_test.loc[seen_mask, "readmit_30d"].astype(int)
    unseen_events = naive_test.loc[~seen_mask, "readmit_30d"].astype(int)

    # Fit once on the naive training rows; early stopping uses the naive validation rows.
    levels = category_levels(naive_train, categorical)
    Xtr = to_lgbm_frame(naive_train, categorical, levels)
    Xva = to_lgbm_frame(naive_valid, categorical, levels)
    Xte = to_lgbm_frame(naive_test, categorical, levels)
    ytr = naive_train.readmit_30d.astype(int).to_numpy()
    yva = naive_valid.readmit_30d.astype(int).to_numpy()
    yte = naive_test.readmit_30d.astype(int).to_numpy()
    params = dict(
        objective="binary", metric="average_precision", learning_rate=0.02,
        n_estimators=2500, num_leaves=63, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        reg_alpha=0.1, reg_lambda=3.0, max_cat_to_onehot=32, cat_smooth=20.0,
        random_state=SEED, n_jobs=4, deterministic=True, force_col_wise=True, verbose=-1,
    )
    model = LGBMClassifier(**params)
    model.fit(
        Xtr, ytr, eval_set=[(Xva, yva)],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)],
    )
    p_te = model.predict_proba(Xte)[:, 1]
    k = math.ceil(0.10 * len(naive_test))
    naive_metrics = core_metrics(yte, p_te, k=k)
    naive_metrics.pop("selected_indices", None)
    seen_metrics = core_metrics(yte[seen_mask.to_numpy()], p_te[seen_mask.to_numpy()])
    unseen_metrics = core_metrics(yte[~seen_mask.to_numpy()], p_te[~seen_mask.to_numpy()])
    # Remove very noisy bootstrap-free fields not central to this audit.
    for obj in [naive_metrics, seen_metrics, unseen_metrics]:
        obj.pop("selected_indices", None)

    grouped = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))["models"]["lgbm_raw"]
    keep = ["n", "events", "auroc", "auprc_average_precision", "brier",
            "brier_skill_score_vs_prevalence", "recall_at_k", "precision_at_k", "lift_at_k"]
    audit = {
        "purpose": "Descriptive leakage risk audit; not used for model selection or test tuning of the reported baseline.",
        "seed": SEED,
        "naive_encounter_random_split": {
            "rows": {"train": len(naive_train), "validation": len(naive_valid), "test": len(naive_test)},
            "best_iteration_by_naive_validation": int(model.best_iteration_),
            "test_encounters_whose_patient_is_in_naive_train": int(seen_mask.sum()),
            "share_of_naive_test_encounters": float(seen_mask.mean()),
            "test_patients": int(naive_test.group_id.nunique()),
            "test_patients_seen_in_naive_train": int(naive_test.loc[seen_mask, "group_id"].nunique()),
            "test_events_in_seen_patients": int(seen_events.sum()),
            "test_events_in_unseen_patients": int(unseen_events.sum()),
            "metrics_all_naive_test": naive_metrics,
            "metrics_naive_test_seen_patients": seen_metrics,
            "metrics_naive_test_unseen_patients": unseen_metrics,
        },
        "patient_grouped_benchmark_reference": {k: grouped[k] for k in keep},
        "descriptive_naive_minus_grouped_raw": {
            k: naive_metrics[k] - grouped[k] for k in ["auroc", "auprc_average_precision", "brier", "recall_at_k"]
        },
        "interpretation_caution": "The naive and grouped test sets are different. This is a diagnostic about patient overlap, not a causal estimate of leakage and not a leaderboard result.",
    }
    write_json(OUT / "leakage_audit.json", audit)
    rows = []
    for model_name, metrics in [
        ("patient_grouped_reference", {k: grouped[k] for k in keep}),
        ("naive_encounter_random_all_test", naive_metrics),
        ("naive_test_seen_patients_only", seen_metrics),
        ("naive_test_unseen_patients_only", unseen_metrics),
    ]:
        rows.append({"model": model_name, **{k: metrics[k] for k in keep}})
    pd.DataFrame(rows).to_csv(OUT / "leakage_audit_summary.csv", index=False)
    print(json.dumps(audit, indent=2)[:7000])


if __name__ == "__main__":
    main()
