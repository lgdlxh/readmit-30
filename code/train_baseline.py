#!/usr/bin/env python3
"""Train READMIT-30 reference baselines and write test risk scores.

Design:
* fixed, patient-grouped train / validation / test data (no test-label fitting);
* race, gender and age are never model inputs;
* LightGBM iterations chosen on a patient-grouped inner holdout from train;
* calibration method selected by grouped CV inside validation only;
* test labels are never read by this file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import (
    NUMERIC_FEATURES,
    RANDOM_STATE,
    all_model_features,
    category_levels,
    load_split,
    to_lgbm_frame,
    to_ohe_frame,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
CONSTANT_FEATURES = {"examide", "citoglipton"}  # constant in the eligible cohort
EPS = 1e-7


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fit_platt(p_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(logit(p_train).reshape(-1, 1), y_train)
    return model


def apply_platt(model: LogisticRegression, p: np.ndarray) -> np.ndarray:
    return model.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def calibration_cv(raw: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    """Compare raw, isotonic and Platt calibration using folds grouped by patient."""
    splitter = GroupKFold(n_splits=5)
    preds = {name: np.zeros(len(y), dtype=float) for name in ["raw", "isotonic", "platt"]}
    for fit_idx, cal_idx in splitter.split(raw.reshape(-1, 1), y, groups):
        preds["raw"][cal_idx] = raw[cal_idx]
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw[fit_idx], y[fit_idx])
        preds["isotonic"][cal_idx] = iso.predict(raw[cal_idx])
        platt = fit_platt(raw[fit_idx], y[fit_idx])
        preds["platt"][cal_idx] = apply_platt(platt, raw[cal_idx])
    scores = {}
    for name, p in preds.items():
        scores[name] = {
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS))),
        }
    winner = min(scores, key=lambda name: (scores[name]["brier"], scores[name]["log_loss"]))
    return {"chosen": winner, "cv_scores": scores}


def fit_final_calibrator(raw_val: np.ndarray, y_val: np.ndarray, choice: str):
    if choice == "raw":
        return None
    if choice == "isotonic":
        return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw_val, y_val)
    if choice == "platt":
        return fit_platt(raw_val, y_val)
    raise ValueError(choice)


def apply_final_calibrator(calibrator, raw: np.ndarray, choice: str) -> np.ndarray:
    if choice == "raw":
        return raw.copy()
    if choice == "isotonic":
        return calibrator.predict(raw)
    if choice == "platt":
        return apply_platt(calibrator, raw)
    raise ValueError(choice)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    data_dir: Path = args.data_dir
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    train = load_split(data_dir, "train")
    valid = load_split(data_dir, "validation")
    test = load_split(data_dir, "test_features")
    y_train = train["readmit_30d"].astype(int).to_numpy()
    y_valid = valid["readmit_30d"].astype(int).to_numpy()
    groups_train = train["group_id"].astype(str).to_numpy()
    groups_valid = valid["group_id"].astype(str).to_numpy()
    assert not set(train["group_id"]) & set(valid["group_id"])

    features_all, categorical_all = all_model_features(list(train.columns))
    categorical = [c for c in categorical_all if c not in CONSTANT_FEATURES]
    numeric = list(NUMERIC_FEATURES)
    active_features = numeric + categorical
    assert len(active_features) == 42
    assert not (set(active_features) & {"race", "gender", "age", "encounter_id", "patient_nbr"})

    levels = category_levels(train, categorical)
    X_train = to_lgbm_frame(train, categorical, levels)
    X_valid = to_lgbm_frame(valid, categorical, levels)
    X_test = to_lgbm_frame(test, categorical, levels)

    # Patient-grouped inner holdout, used only to select boosting rounds.
    unique_train_groups = np.array(sorted(set(groups_train)))
    n_inner = max(1, int(0.15 * len(unique_train_groups)))
    inner_groups = set(unique_train_groups[-n_inner:])
    inner_mask = np.array([g in inner_groups for g in groups_train])
    X_fit, y_fit = X_train.loc[~inner_mask], y_train[~inner_mask]
    X_early, y_early = X_train.loc[inner_mask], y_train[inner_mask]
    assert len(set(groups_train[~inner_mask]) & set(groups_train[inner_mask])) == 0

    lgb_params = dict(
        objective="binary",
        metric="average_precision",
        learning_rate=0.02,
        n_estimators=2500,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=3.0,
        max_cat_to_onehot=32,
        cat_smooth=20.0,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    probe = LGBMClassifier(**lgb_params)
    t0 = time.time()
    probe.fit(
        X_fit, y_fit,
        eval_set=[(X_early, y_early)],
        callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(0)],
    )
    best_iteration = int(probe.best_iteration_)
    assert best_iteration >= 1
    final_params = dict(lgb_params)
    final_params["n_estimators"] = best_iteration
    model = LGBMClassifier(**final_params)
    model.fit(X_train, y_train)
    fit_seconds = time.time() - t0
    raw_valid = model.predict_proba(X_valid)[:, 1]
    raw_test = model.predict_proba(X_test)[:, 1]

    calibration = calibration_cv(raw_valid, y_valid, groups_valid)
    choice = calibration["chosen"]
    calibrator = fit_final_calibrator(raw_valid, y_valid, choice)
    calibrated_valid = apply_final_calibrator(calibrator, raw_valid, choice)
    calibrated_test = apply_final_calibrator(calibrator, raw_test, choice)
    assert np.isfinite(calibrated_test).all()
    assert ((calibrated_test >= 0) & (calibrated_test <= 1)).all()

    pd.DataFrame({"case_id": valid["case_id"], "raw_score": raw_valid, "risk_score": calibrated_valid}).to_csv(
        out / "validation_predictions_lgbm.csv", index=False
    )
    pd.DataFrame({"case_id": test["case_id"], "raw_score": raw_test, "risk_score": calibrated_test}).to_csv(
        out / "predictions_lgbm_raw_and_calibrated.csv", index=False
    )
    predictions = pd.DataFrame({"case_id": test["case_id"], "risk_score": calibrated_test})
    predictions.to_csv(out / "predictions.csv", index=False)
    predictions.to_csv(out / "submission.csv", index=False)
    joblib.dump(model, out / "model_lgbm.joblib", compress=3)

    # Interpretable reference: logistic regression on one-hot features.
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=True)
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", ohe, categorical),
    ], remainder="drop")
    logistic = Pipeline([
        ("prep", preprocess),
        ("clf", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=args.seed)),
    ])
    t1 = time.time()
    logistic.fit(to_ohe_frame(train, categorical), y_train)
    logistic_valid = logistic.predict_proba(to_ohe_frame(valid, categorical))[:, 1]
    logistic_test = logistic.predict_proba(to_ohe_frame(test, categorical))[:, 1]
    logistic_seconds = time.time() - t1
    pd.DataFrame({"case_id": valid["case_id"], "risk_score": logistic_valid}).to_csv(
        out / "validation_predictions_logistic.csv", index=False
    )
    pd.DataFrame({"case_id": test["case_id"], "risk_score": logistic_test}).to_csv(
        out / "predictions_logistic.csv", index=False
    )

    # Heuristic reference that uses previous inpatient visits only (a common shortcut).
    prior_valid = np.clip(valid["number_inpatient"].to_numpy(dtype=float) / 20.0, 0.0, 1.0)
    prior_test = np.clip(test["number_inpatient"].to_numpy(dtype=float) / 20.0, 0.0, 1.0)
    pd.DataFrame({"case_id": test["case_id"], "risk_score": prior_test}).to_csv(
        out / "predictions_prior_inpatient.csv", index=False
    )
    pd.DataFrame({"case_id": valid["case_id"], "risk_score": prior_valid}).to_csv(
        out / "validation_predictions_prior_inpatient.csv", index=False
    )

    importance = pd.DataFrame({
        "feature": active_features,
        "gain": model.booster_.feature_importance(importance_type="gain"),
        "split_count": model.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    importance.to_csv(out / "feature_importance.csv", index=False)

    summary = {
        "dataset": "READMIT-30 v1.0",
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "versions": {"lightgbm": lgb.__version__, "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "random_state": args.seed,
        "rows": {"train": len(train), "validation": len(valid), "test": len(test)},
        "positive_rates": {"train": float(y_train.mean()), "validation": float(y_valid.mean())},
        "features": {
            "allowed_count": len(features_all),
            "active_model_features": active_features,
            "dropped_constant_features": sorted(CONSTANT_FEATURES),
            "excluded_protected_audit_only": ["race", "gender", "age"],
            "excluded_identifiers": ["case_id", "group_id", "encounter_id", "patient_nbr"],
            "test_target_columns_read_by_this_script": False,
        },
        "lightgbm": {
            "type": "LGBMClassifier binary, native categorical features",
            "params": final_params,
            "inner_early_stopping_metric": "average_precision",
            "inner_early_stopping_patience": 120,
            "best_iteration": best_iteration,
            "inner_validation_groups": int(n_inner),
            "inner_validation_rows": int(inner_mask.sum()),
            "full_train_rows": int(len(train)),
            "fit_seconds_including_probe": round(fit_seconds, 3),
        },
        "calibration": {"selected_on_validation_grouped_5fold": calibration, "method_applied": choice},
        "logistic": {
            "type": "Binary logistic regression, C=1.0, one-hot min_frequency=20, median imputation, standardized numeric",
            "fit_seconds": round(logistic_seconds, 3),
        },
        "heuristic": {"type": "prior inpatient visits only", "score": "clip(number_inpatient / 20, 0, 1)", "calibrated_probability": False},
        "total_seconds": round(time.time() - started, 3),
    }
    # Logistic one-hot dimension is read from the fitted encoder without storing the whole object.
    try:
        cat_pipe = logistic.named_steps["prep"].named_transformers_["cat"]
        summary["logistic"]["one_hot_output_features"] = int(len(cat_pipe.get_feature_names_out()))
    except Exception:
        summary["logistic"].pop("one_hot_output_features", None)
    write_json(out / "training_summary.json", summary)
    print(json.dumps({
        "best_iteration": best_iteration,
        "calibration": calibration,
        "fit_seconds": round(fit_seconds, 2),
        "logistic_seconds": round(logistic_seconds, 2),
        "rows": summary["rows"],
    }, indent=2))
    print("Wrote outputs to", out)


if __name__ == "__main__":
    main()
