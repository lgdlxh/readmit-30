#!/usr/bin/env python3
"""Evaluate READMIT-30 test predictions with patient-cluster bootstrap intervals."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from preprocessing import CAPACITY_RATE, RANDOM_STATE, TARGET, load_labels, load_audit

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
EPS = 1e-7
BOOTSTRAP_SEED = 20261220


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ece(y: np.ndarray, p: np.ndarray, bins: np.ndarray) -> float:
    total = len(y)
    value = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if mask.any():
            value += mask.sum() / total * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(value)


def top_k(y: np.ndarray, p: np.ndarray, k: int, tie_key: np.ndarray | None = None) -> dict:
    k = int(min(k, len(y)))
    if tie_key is None:
        tie_key = np.arange(len(y))
    order = np.lexsort((tie_key, -p))
    chosen = order[:k]
    tp = int(y[chosen].sum())
    events = int(y.sum())
    prevalence = float(y.mean())
    precision = tp / k if k else float("nan")
    recall = tp / events if events else float("nan")
    return {
        "k": k,
        "capacity_rate": k / len(y),
        "selected_indices": chosen,
        "true_positives": tp,
        "false_positives": k - tp,
        "missed_events": events - tp,
        "precision_at_k": float(precision),
        "recall_at_k": float(recall),
        "lift_at_k": float(precision / prevalence) if prevalence else float("nan"),
        "number_needed_to_screen": float(k / tp) if tp else None,
        "expected_true_positives_random": float(k * prevalence),
        "true_positives_over_random": float(tp - k * prevalence),
    }


def core_metrics(y: np.ndarray, p: np.ndarray, k: int | None = None, tie_key: np.ndarray | None = None) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    assert len(y) == len(p)
    assert np.isfinite(p).all()
    if k is None:
        k = math.ceil(CAPACITY_RATE * len(y))
    prevalence = float(y.mean())
    brier = float(brier_score_loss(y, p))
    brier_ref = float(np.mean((y - prevalence) ** 2))
    out = {
        "n": int(len(y)),
        "events": int(y.sum()),
        "prevalence": prevalence,
        "auroc": float(roc_auc_score(y, p)),
        "auprc_average_precision": float(average_precision_score(y, p)),
        "brier": brier,
        "brier_skill_score_vs_prevalence": float(1 - brier / brier_ref),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS))),
        "ece_equal_width_10": ece(y, p, np.linspace(0, 1, 11)),
        "ece_quantile_10": ece(y, p, np.quantile(p, np.linspace(0, 1, 11)).clip(0, 1)),
        "mean_predicted_risk": float(p.mean()),
        "observed_risk": prevalence,
        "calibration_in_the_large": float(p.mean() - prevalence),
    }
    tk = top_k(y, p, k, tie_key)
    for key, value in tk.items():
        if key != "selected_indices":
            out[key] = value
    return out


def percentile_ci(values: list[float]) -> list[float] | None:
    clean = [v for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return [float(np.quantile(clean, 0.025)), float(np.quantile(clean, 0.975))]


def bootstrap_metrics(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_boot: int, seed: int) -> dict:
    """Resample whole patients (clusters) with replacement."""
    codes, unique_groups = pd.factorize(groups, sort=True)
    n_groups = len(unique_groups)
    rng = np.random.default_rng(seed)
    names = ["auroc", "auprc_average_precision", "brier", "brier_skill_score_vs_prevalence", "recall_at_k", "precision_at_k"]
    samples: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(n_boot):
        chosen_groups = rng.integers(0, n_groups, size=n_groups)
        counts = np.bincount(chosen_groups, minlength=n_groups)
        row_counts = counts[codes]
        idx = np.repeat(np.arange(len(y)), row_counts)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        pb = p[idx]
        kb = math.ceil(CAPACITY_RATE * len(yb))
        mb = core_metrics(yb, pb, k=kb)
        for name in names:
            samples[name].append(mb[name])
    return {
        "method": "patient-cluster percentile bootstrap; whole group_id clusters resampled with replacement; capacity recomputed per replicate",
        "replicates_requested": n_boot,
        "replicates_valid": len(samples["auroc"]),
        "seed": seed,
        "ci95": {name: percentile_ci(vals) for name, vals in samples.items()},
    }


def load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    assert {"case_id", "risk_score"} <= set(frame.columns), f"bad columns in {path}"
    assert frame.case_id.is_unique
    assert frame.risk_score.notna().all()
    assert np.isfinite(frame.risk_score).all()
    assert ((frame.risk_score >= 0) & (frame.risk_score <= 1)).all(), f"risk_score outside [0,1] in {path}"
    return frame


def calibration_bins(y: np.ndarray, p: np.ndarray, bins_count: int = 10) -> pd.DataFrame:
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins_count + 1)))
    rows = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == len(edges) - 2 else p < hi)
        if mask.any():
            rows.append({
                "bin": i + 1, "count": int(mask.sum()),
                "risk_min": float(lo), "risk_max": float(hi),
                "mean_predicted": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
                "events": int(y[mask].sum()),
                "calibration_gap": float(p[mask].mean() - y[mask].mean()),
            })
    return pd.DataFrame(rows)


def subgroup_table(frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, k: int) -> pd.DataFrame:
    selected = top_k(y, p, k)["selected_indices"]
    sel_mask = np.zeros(len(y), dtype=bool)
    sel_mask[selected] = True
    rows = []
    for attr in ["race", "gender", "age"]:
        values = frame[attr].replace({"": "(missing)"})
        for value in sorted(values.unique()):
            mask = (values == value).to_numpy()
            yy, pp = y[mask], p[mask]
            n = int(mask.sum())
            events = int(yy.sum())
            row = {
                "attribute": attr, "group": value, "n": n, "events": events,
                "prevalence": float(events / n),
                "mean_predicted_risk": float(pp.mean()),
                "calibration_gap": float(pp.mean() - yy.mean()),
                "auroc": float(roc_auc_score(yy, pp)) if len(set(yy)) == 2 else None,
                "auprc_average_precision": float(average_precision_score(yy, pp)) if len(set(yy)) == 2 else None,
                "selected_n": int(sel_mask[mask].sum()),
                "selection_rate": float(sel_mask[mask].mean()),
                "recall_at_global_k": float(int(yy[sel_mask[mask]].sum()) / events) if events else None,
                "precision_within_selected": float(yy[sel_mask[mask]].mean()) if sel_mask[mask].any() else None,
                "events_captured": int(yy[sel_mask[mask]].sum()),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    out: Path = args.output_dir
    labels = load_labels(args.data_dir)
    audit = load_audit(args.data_dir, "test")
    assert len(labels) == 20076
    k = math.ceil(CAPACITY_RATE * len(labels))

    model_specs = {
        "lgbm_calibrated_main": ("predictions.csv", "LightGBM (platt-calibrated on validation)"),
        "lgbm_raw": ("predictions_lgbm_raw_and_calibrated.csv", "LightGBM raw probability (score column raw_score)"),
        "logistic_reference": ("predictions_logistic.csv", "Logistic regression on one-hot features"),
        "prior_inpatient_heuristic": ("predictions_prior_inpatient.csv", "Prior inpatient visits only; not a calibrated probability"),
    }
    all_metrics = {
        "dataset": "READMIT-30 v1.0",
        "evaluation_unit": "one eligible encounter; split kept whole patients together",
        "capacity_rule": {"fraction": CAPACITY_RATE, "k": k, "n": len(labels), "tie_break": "ascending case_id"},
        "primary_metric": "AUPRC (average precision)",
        "co_primary_operational_metric": "Recall@10% (events captured in top-K)",
        "calibration_metrics": "Brier, Brier skill score, ECE; no test-based recalibration",
        "models": {},
    }
    summary_rows = []
    bootstrap_rows = []
    predictions_for_groups = None
    for name, (filename, label) in model_specs.items():
        path = out / filename
        if not path.exists():
            print("SKIP missing", path)
            continue
        pred = load_predictions(path)
        joined = labels.merge(pred[["case_id", "risk_score"]], on="case_id", how="inner", validate="one_to_one")
        assert len(joined) == len(labels), f"predictions do not cover all test cases: {name}"
        joined = joined.sort_values("case_id").reset_index(drop=True)
        y = joined[TARGET].to_numpy(dtype=int)
        p = joined["risk_score"].to_numpy(dtype=float)
        if name == "lgbm_raw":
            raw = pd.read_csv(out / filename)
            p = raw.sort_values("case_id")["raw_score"].to_numpy(dtype=float)
            joined = labels.sort_values("case_id").reset_index(drop=True)
            joined["risk_score"] = p
            y = joined[TARGET].to_numpy(dtype=int)
        m = core_metrics(y, p, k=k)
        m["label"] = label
        m["source_file"] = filename
        if args.bootstrap > 0:
            bm = bootstrap_metrics(y, p, joined["group_id"].to_numpy(), args.bootstrap, args.seed)
            m["bootstrap"] = bm
            for metric, ci in bm["ci95"].items():
                if ci:
                    bootstrap_rows.append({"model": name, "metric": metric, "estimate": m[metric], "ci_low": ci[0], "ci_high": ci[1]})
        all_metrics["models"][name] = m
        summary_rows.append({
            "model": name, "label": label, "n": m["n"], "events": m["events"],
            "AUROC": m["auroc"], "AUPRC": m["auprc_average_precision"], "Brier": m["brier"],
            "Brier_Skill_Score": m["brier_skill_score_vs_prevalence"],
            "Recall_at_10pct": m["recall_at_k"], "Precision_at_10pct": m["precision_at_k"],
            "Lift_at_10pct": m["lift_at_k"], "True_Positives_in_topK": m["true_positives"],
            "Events_over_random": m["true_positives_over_random"],
            "ECE_equal_width": m["ece_equal_width_10"], "ECE_quantile": m["ece_quantile_10"],
        })
        if name == "lgbm_calibrated_main":
            predictions_for_groups = joined[["case_id", "group_id", TARGET, "risk_score"]].copy()
            calibration_bins(y, p).to_csv(out / "calibration_bins.csv", index=False)
            # The merged audit order is labels order, but tie-break must be ascending case_id as in main evaluation.
            audit_order = audit.set_index("case_id").loc[joined["case_id"]].reset_index()
            sub = subgroup_table(audit_order, y, p, k)
            sub.to_csv(out / "subgroup_metrics.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(out / "metrics_summary.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out / "bootstrap_intervals.csv", index=False)
    all_metrics["comparison"] = {}
    if "lgbm_calibrated_main" in all_metrics["models"] and "logistic_reference" in all_metrics["models"]:
        a = all_metrics["models"]["lgbm_calibrated_main"]
        b = all_metrics["models"]["logistic_reference"]
        all_metrics["comparison"] = {
            "lgbm_minus_logistic": {
                "AUPRC": a["auprc_average_precision"] - b["auprc_average_precision"],
                "AUROC": a["auroc"] - b["auroc"],
                "Brier": a["brier"] - b["brier"],
                "Recall_at_10pct": a["recall_at_k"] - b["recall_at_k"],
            },
            "note": "Descriptive held-out differences only; no test-set model selection. Separate patient-cluster 95% intervals are reported in bootstrap_intervals.csv.",
        }
    write_json(out / "metrics.json", all_metrics)
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("bootstrap rows", len(bootstrap_rows))


if __name__ == "__main__":
    main()
