"""Shared, leakage-aware preprocessing for the READMIT-30 baseline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]
PROTECTED_AUDIT_ONLY = ["race", "gender", "age"]
IDENTIFIERS = ["encounter_id", "patient_nbr"]
TARGET_SOURCE = "readmitted"
TARGET = "readmit_30d"
CAPACITY_RATE = 0.10
MISSING_CATEGORY = "__MISSING__"
RANDOM_STATE = 20261220


def all_model_features(train_columns: list[str]) -> tuple[list[str], list[str]]:
    """Read the 44 allowed features from a train frame, minus constants."""
    reserved = {"case_id", "group_id", TARGET}
    features = [c for c in train_columns if c not in reserved]
    assert len(features) == 44, f"expected 44 allowed features, got {len(features)}"
    assert not (set(features) & set(PROTECTED_AUDIT_ONLY + IDENTIFIERS))
    categorical = [c for c in features if c not in NUMERIC_FEATURES]
    return features, categorical


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / ("test_features.csv" if split == "test" else f"{split}.csv")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in NUMERIC_FEATURES:
        frame[c] = pd.to_numeric(frame[c], errors="raise").astype(float)
    return frame


def load_labels(data_dir: Path) -> pd.DataFrame:
    labels = pd.read_csv(data_dir / "evaluation_only" / "test_labels.csv", dtype={"case_id": str, "group_id": str})
    labels[TARGET] = labels[TARGET].astype(int)
    return labels


def load_audit(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / (
        "evaluation_only/test_audit_attributes.csv"
        if split == "test"
        else f"{split}_audit_attributes.csv"
    )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def to_lgbm_frame(frame: pd.DataFrame, categorical: list[str], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Return numeric float columns and ordered pandas categorical columns."""
    out = pd.DataFrame(index=frame.index)
    for c in NUMERIC_FEATURES:
        out[c] = frame[c].astype(float)
    for c in categorical:
        values = frame[c].astype(str).replace({"": MISSING_CATEGORY})
        out[c] = pd.Categorical(values, categories=categories[c], ordered=False)
    return out


def category_levels(train: pd.DataFrame, categorical: list[str]) -> dict[str, list[str]]:
    levels = {}
    for c in categorical:
        vals = sorted(set(train[c].astype(str).replace({"": MISSING_CATEGORY}).unique()))
        levels[c] = vals
    return levels


def to_ohe_frame(frame: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """Raw strings with an explicit missing token for the sklearn pipeline."""
    out = pd.DataFrame(index=frame.index)
    for c in NUMERIC_FEATURES:
        out[c] = frame[c].astype(float)
    for c in categorical:
        out[c] = frame[c].astype(str).replace({"": MISSING_CATEGORY})
    return out


def top_k_indices(case_ids: pd.Series, risk: np.ndarray, k: int) -> np.ndarray:
    """Descending risk, deterministic ascending case_id tie-break."""
    order = sorted(range(len(case_ids)), key=lambda i: (-float(risk[i]), str(case_ids.iloc[i])))
    return np.asarray(order[:k], dtype=int)
