# READMIT-30

**A 30-day readmission risk-stratification benchmark under fixed follow-up capacity**  
`Python` · `LightGBM` · `healthcare` · `benchmark` · `calibration`

> Starting from 101,766 real diabetic inpatient encounters, READMIT-30 provides a patient-isolated benchmark — task definition, dataset resource, and reproducible baseline — for 30-day readmission risk. Under a capacity of roughly **10 follow-up slots per 100 discharges**, it evaluates **ranking, probability calibration, and fixed-capacity decisions** together.

![status](https://img.shields.io/badge/version-v1.0-2f6f4e) ![tasks](https://img.shields.io/badge/task%20%2F%20data%20%2F%20baseline-A%20%2B%20B%20%2B%20C-1f6feb) ![python](https://img.shields.io/badge/Python-3.12-8957e5)

[**English**](README.md) · [简体中文](README.zh-CN.md)

---

## 1. Task definition

| Item | Content |
|---|---|
| Target | Predict `readmit_30d` for an eligible inpatient encounter (`readmitted == '<30'` in the source data) |
| Decision constraint | Fixed-capacity Top-K: 20,076 test encounters, K = ⌈10%⌉ = **2,008** |
| Primary metric | **AUPRC**; co-primary operational metric **Recall@10%** |
| Companion reports | AUROC, Brier, Brier Skill Score, ECE, Precision@10%, Lift, patient-cluster bootstrap intervals, subgroup differences |
| Forbidden features | `race`, `gender`, `age` are audit-only and **never model inputs**; `case_id` / `group_id` are not predictors |
| Privacy / leakage | Patient-grouped 60/20/20 split with zero overlap; the test set exposes features only — no labels, no `group_id` |

The task tests whether an autonomous data-science system can first catch traps such as **death / hospice discharge destinations, repeated encounters for the same patient, and missing ≠ negative**, then output calibrated probabilities and an actionable fixed-capacity list. It is not a plain AUC-maximization exercise.

---

## 2. Data

| Item | Content |
|---|---|
| Original source | [UCI ML Repository #296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) — Diabetes 130-US Hospitals for Years 1999–2008 |
| Original license | CC BY 4.0, DOI `10.24432/C5230J` |
| Raw scale | 101,766 encounters · 71,518 patients · 50 columns · 130 US hospitals / networks · 1999–2008 |
| Eligible cohort | Exclude 2,423 death / hospice-related discharges → **99,343 encounters, 69,990 patients, 11,314 events (11.389%)** |
| Split | Train 59,441 · validation 19,826 · test 20,076; patient groups 41,994 / 13,998 / 13,998; **zero overlap** |
| Test set | 20,076 encounters, 2,352 events; no labels, no patient group ID; capacity K = 2,008 |
| Model input | 44 allowed fields (8 numeric + 3 admission/discharge codes + 3 diagnosis codes + 2 lab-result categories + 23 medications + 5 others) |

See [`data-card.md`](data-card.md) for the full dataset card and Datasheet. Original files and the complete package are in [Release v1.0](https://github.com/lgdlxh/readmit-30/releases/tag/v1.0).

---

## 3. Reference baseline results (locked test set)

Main model: **LightGBM + Platt calibration** (raw / isotonic / Platt selected on validation with patient-grouped 5-fold; 1,000 patient-cluster bootstrap resamples).

| Model | AUPRC | AUROC | Brier | Brier Skill | Recall@10% | Precision@10% | TP@K |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM main baseline (Platt)** | **0.2181** | 0.6622 | 0.0992 | 0.0407 | 0.2228 | 0.2610 | **524** |
| Logistic regression reference | 0.2114 | 0.6440 | 0.1001 | 0.0320 | 0.2266 | 0.2654 | 533 |
| Prior-visits-only heuristic | 0.1747 | 0.6045 | 0.1082 | −0.0465 | 0.2011 | 0.2356 | 473 |
| Constant prevalence (theoretical reference) | 0.1172 | 0.5000 | 0.1034 | 0 | 0.1000 | 0.1172 | ~235 |

![Reference performance on the locked test set: AUPRC, Recall@10% and Brier Skill](figures/metrics_comparison.png)

Main baseline 95% patient-cluster intervals: AUPRC **0.2012–0.2376**, Recall@10% **0.2059–0.2396**, Brier Skill **0.0330–0.0497**, equal-frequency ECE **0.0059**.

Reading boundaries:

- The fixed list captures 524 / 2,352 events, **misses 1,828**, and **raises 1,484 false alarms**; PPV is 26.1%. It is a reproducible **lower-bound baseline** with signal, not a clinical tool.
- A row-random split makes **35.27%** of test encounters come from patients already seen in training and makes AUPRC look like **0.2351**; patient isolation gives **0.2181**. This is a diagnostic comparison, not a leaderboard score.

### 3.1 Leakage audit (diagnostic only, not used for model selection)

| Split | Test encounters from training-seen patients | AUPRC | Recall@10% |
|---|---:|---:|---:|
| Row-random split (diagnostic) | **35.27%** | 0.2351 | 0.2482 |
| Patient-isolated split (official) | 0% by construction | **0.2181** | **0.2228** |

![Leakage audit: row-random split AUPRC 0.2351 vs patient-level split 0.2181](figures/leakage_split_comparison.png)

The official split keeps patient groups disjoint; the row-random run is reported only to show how patient overlap can inflate both ranking and calibration quality.

---

## 4. Design Decisions

- **Patient-level split, not row-level.** One patient can contribute multiple encounters. A row split leaks identity and systematically overstates performance; patient-level 60/20/20 keeps the test set honest.
- **Exclude death / hospice discharges before defining the target.** These encounters are not ordinary follow-up candidates. The exclusion is a pre-registered rule (2,423 encounters) and is documented in the data card.
- **AUPRC + Recall@10%, not accuracy.** The event rate is 11.389%, so accuracy is misleading. With a fixed K = 2,008, AUPRC captures ranking quality and Recall@10% captures the operational decision.
- **LightGBM + Platt calibration.** Validation-fold Brier: raw **0.096823**, isotonic **0.096409**, Platt **0.096326** → Platt selected. Because calibration is monotonic, it improves probability quality (test ECE 0.00520 vs raw 0.01264; Brier Skill 0.0407 vs 0.0366) without changing AUPRC / AUROC / Top-K.
- **Patient-cluster bootstrap.** All uncertainty intervals resample whole `group_id` clusters (1,000 times), not individual rows, so repeated encounters do not artificially shrink intervals.
- **Audit-only protected attributes.** `race`, `gender`, and `age` are never model inputs; they are used only for post-hoc subgroup error analysis.

---

## 5. Component comparisons (what each choice adds)

| Component | Comparison | Evidence |
|---|---|---|
| Model capacity | LightGBM vs logistic regression | AUPRC **0.2181 vs 0.2114**, AUROC 0.6622 vs 0.6440; but logistic regression Recall@10% is **0.2266 vs 0.2228** — do not hide the trade-off |
| Probability calibration | raw vs isotonic vs Platt | validation Brier 0.096823 → 0.096409 → **0.096326**; test ECE 0.01264 → 0.00520; Brier Skill 0.0366 → 0.0407 |
| Feature signal | prior-visits-only heuristic vs full model | AUPRC 0.1747 → **0.2181**; Recall@10% 0.2011 → **0.2228** |
| Leakage control | row-random vs patient-isolated | AUPRC 0.2351 → **0.2181**; 35.27% of row-split test encounters overlap training patients |

---

## 6. What did not work / limitations

- **Logistic regression is not uniformly worse:** it gets slightly higher Recall@10% (0.2266 vs 0.2228, overlapping bootstrap intervals). We keep AUPRC as primary and report both, rather than cherry-picking one metric.
- **Isotonic calibration was not selected:** it was very close to Platt on validation Brier (0.096409 vs 0.096326) but slightly worse. The difference is small; this is a weak preference, not proof of general superiority.
- **Calibration does not fix ranking:** Platt calibration leaves AUPRC/AUROC/Top-K unchanged, as expected for a monotone transform; it improves probability quality only.
- **Subgroup gaps remain:** global Top-K recall is 0.1639 for ages 80–89 and 0.1912 for 90–100, versus 0.2228 overall. The minimum qualifying subgroup ratio is 0.735, only just above the 0.70 guardrail — this is **not** a claim of fairness.
- **Historical data and label limits:** 1999–2008 US records; the label is a recorded readmission field, not all-cause or preventable readmission; missingness is non-random (e.g., `weight` 96.9% missing). Not for clinical use.

---

## 7. My contributions

READMIT-30 is my **individual contributor** project in the “Autonomous Data Science System Ecosystem Co-building Program” (Tsinghua University Database Group, Prof. Guoliang Li's team × Heywhale). I designed the task definition, patient-level split, leakage audit, baseline/evaluation pipeline, and documentation in this repository. Every reported number can be reproduced with `python code/run_all.py` and checked with `python code/validate_outputs.py` (expected `status: PASS`, `patient_overlap: 0`, `top_k: 2008`, `true_positives_at_k: 524`). The project does not claim endorsement by the organizers or the original data authors.

---

## 8. Repository structure

```mermaid
flowchart LR
    A["UCI raw: 101,766 encounters"] --> B["Exclude 2,423 death / hospice discharges"]
    B --> C["Eligible cohort: 99,343 encounters / 69,990 patients"]
    C --> D["Patient-level 60/20/20 split, zero overlap"]
    D --> E["LightGBM + Platt calibration"]
    E --> F["Fixed-capacity Top-K: K = 2,008"]
    F --> G["Patient-cluster bootstrap + subgroup audit"]
```

```text
.
├── README.md
├── README.zh-CN.md
├── data-card.md              # Dataset card + Datasheet
├── docs/
│   ├── task-definition.md    # Package A summary
│   ├── dataset.md            # Package B summary
│   ├── solution.md           # Package C summary
│   └── LICENSE-DATA.txt      # Data and docs: CC BY 4.0
├── code/                     # Reproducible baseline (LightGBM / logistic regression / evaluation / leakage audit / validation)
├── figures/                  # Cohort flow, model comparison, calibration curve, leakage audit
├── CITATION.cff
├── LICENSE                   # Code: MIT
└── requirements.txt
```

**Complete package (derived data, original UCI files, test gold labels, reports, all outputs)** in [Release v1.0](https://github.com/lgdlxh/readmit-30/releases/tag/v1.0):

- `READMIT-30_A_task_definition_v1.0.zip` — task definition package (task definition, evaluation protocol, research rationale)
- `READMIT-30_B_dataset_v1.0.zip` — dataset resource package (derived data, dataset card, licenses, rebuild and validation code)
- `READMIT-30_C_solution_baseline_v1.0.zip` — solution baseline package (LightGBM / logistic regression baseline, evaluation, leakage audit, report)

---

## 9. Quick start

```bash
git clone https://github.com/lgdlxh/readmit-30.git
cd readmit-30

# 1) Download package B from the Release and extract its data/ directory into the repo root
#    (or rebuild from the original UCI files following docs/dataset.md)
# 2) Install dependencies and reproduce everything
pip install -r code/requirements.txt
python code/run_all.py
```

`run_all.py` runs: train → evaluation and bootstrap → leakage audit → Top-K list and manifest → automatic validation. Individual steps:

```bash
python code/validate_outputs.py   # expected: status PASS, patient_overlap: 0, top_k: 2008, true_positives_at_k: 524
```

---

## 10. Limitations & ethics

- Data are retrospective US records from 1999–2008; the label is only `readmitted == '<30'`, not all-cause or preventable readmission.
- Missingness is not random (`weight` 96.9%, `max_glu_serum` 94.8%, `A1Cresult` 83.1%); missing values are an explicit category, not negative.
- Subgroup recall at global Top-K is 0.1639 for ages 80–89 and 0.1912 for 90–100, below the overall 0.2228; the fairness guardrail is barely passed and does **not** mean fairness.
- UCI data have been public for years; models may have seen the original data. The benchmark uses re-indexing and hidden test labels to support controlled blind evaluation, but cannot eliminate pretraining memory.
- **Not for clinical diagnosis, treatment, insurance, or individual risk decisions.**

---

## 11. Citation & license

If you use this benchmark, please cite READMIT-30 and the original UCI dataset (see [`CITATION.cff`](CITATION.cff)):

> Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US hospitals for years 1999–2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

Code is MIT ([`LICENSE`](LICENSE)); derived data, documentation, and figures are CC BY 4.0 ([`docs/LICENSE-DATA.txt`](docs/LICENSE-DATA.txt)). This project is an individual contributor work in the “Autonomous Data Science System Ecosystem Co-building Program” (Tsinghua University Database Group, Prof. Guoliang Li's team × Heywhale) and does not represent endorsement by the organizers or the original data authors.