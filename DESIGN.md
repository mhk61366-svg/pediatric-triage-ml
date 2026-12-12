# DESIGN.md — Pediatric Disease Risk Stratification System

Course: AIC-301 Machine Learning, Semester Design Project (CCP), Fall 2026
Deadline: **12 Dec 2026**
Status: **Gates 1 to 5 complete. Stage 6 (integration, UI polish, demo rehearsal) in progress.**
Legend: **[FIXED]** decided and implemented · **[OPEN]** still pending

---

## 1. What this project is

A decision-support tool for pediatric outpatient triage (illustrative hospital scenario). Input: age, sex and the symptoms a nurse ticks. Output: a **risk category** (High, Moderate, Low), a **confidence score**, and the **top 3 contributing answers**, with a visible disclaimer that this is decision support, not diagnosis.

The core of the work is a fair comparison of classical ML models under identical conditions, then selecting one that meets the client constraints with numeric justification.

## 2. Client constraints [FIXED]

| Constraint | Target | Where it is checked | Result |
|---|---|---|---|
| High-Risk recall | >= 92% | Test split, final model | **99.87%** (2,291 of 2,294) |
| Overall accuracy (3 tiers) | >= 85% | Test split, final model | **98.65%** |
| Prediction latency | <= 2 s per patient, CPU only | End to end (section 7) | **p95 45 ms (library), 56.5 ms (API)** |
| Hardware | CPU only, no GPU dependency | Whole project | Met |

High-Risk class = pneumonia, bronchiolitis, croup, whooping cough, epiglottitis, anaphylaxis.

## 3. Dataset [FIXED]

- DDXPlus, English version (public, synthetic, about 1.3M records in total). No real hospital data.
- Filter to **age <= 12**. Use the **official train / validation / test splits**, never re-split.
- After the filter: train 132,757 / validation 17,110 / test 17,366 rows. 42 of the 49 conditions remain. High-Risk is about 13% of rows. Bronchiolitis is very rare: 261 / 28 / 36 rows.
- `DIFFERENTIAL_DIAGNOSIS` and `INITIAL_EVIDENCE` are **never used as features** (the first leaks the label, the second is redundant). The target is derived from `PATHOLOGY` only.
- Evidence fields are coded and some are multi-valued. They are parsed with the dataset's own metadata files.
- **Vaccination status** exists as evidence E_209 ("Are your vaccinations up to date?"). It occurs in only 8 of the 42 conditions (about 90% of whooping cough cases). Kept as a model input and documented as a synthetic-data artifact.
- Excessive alcohol (E_78) and cigarette smoking (E_79) appear in children's records. They are implausible and were **excluded**.
- **The test split is touched exactly once**, by `src/final_test.py` (done on 11 Dec 2026).
- EDA findings recorded for the report: no missing values; about 3.8% duplicate profiles within train (1.3% complete duplicates); 4.4% of validation rows match a train row; no label collisions (no age/sex/evidence combination maps to two pathologies).

## 4. Risk categories [FIXED]

- **High:** the six conditions in the brief.
- **Moderate / Low:** the instructor left this definition to the team. Every non-High condition is assigned by its dataset **severity score** (1 = most severe, 5 = least): severity <= 3 is **Moderate**, severity 4 or 5 is **Low**. The mapping is one dictionary (`RISK_TIER_MAP` in `src/config.py`); changing it and re-running the pipeline is enough.
- Target = risk tier derived from `PATHOLOGY`.
- **High-Risk recall is measured on the collapsed High tier.** Per-condition recall for the six conditions is a required secondary analysis; Bronchiolitis is a fragile sample (28 validation / 36 test cases).
- Feasibility probe on validation (gradient boosting, not a candidate model): the curated form questions reach about 98.7% 3-tier accuracy and 100% High-Risk recall, against 99.99% and 99.95% using all evidences.

## 5. Models [FIXED]

| Model | Why it is here | Outcome |
|---|---|---|
| Logistic Regression | Interpretable baseline, fast | Val accuracy 0.9670, macro-F1 0.9745 |
| Random Forest | Strong accuracy, native importance | **Selected.** Val accuracy 0.9866, macro-F1 0.9897 |
| Linear SVM (calibrated) | Margin-based classifier | Val accuracy 0.9621, macro-F1 0.9698; misses 8 of 28 validation bronchiolitis cases |

- All three are trained on identical splits, the same seed (42) and the same Strategy B preprocessing.
- **SVM implementation (Gate 4 decision):** `LinearSVC` inside `CalibratedClassifierCV` (sigmoid, 3-fold). A kernel SVM is too slow to tune with 5-fold CV on 132,757 rows. The fallback rule (replace the SVM with another model) was not needed.
- **Tuning (all on the full train split, 5-fold stratified CV, scored by macro-F1, best configuration refitted on full train):**
  - Logistic Regression: C in {0.01, 0.1, 1, 10, 100} x class_weight {none, balanced}; best C = 100, balanced; CV macro-F1 0.9732 +/- 0.0009.
  - Random Forest: 12 randomized candidates; best n_estimators = 200, max_depth = none, min_samples_leaf = 1, balanced_subsample; CV macro-F1 0.9887 +/- 0.0007.
  - Linear SVM: C in {0.001, 0.01, 0.1, 1, 10}; best C = 10; CV macro-F1 0.9677 +/- 0.0011.
  - Best C sat at the upper grid edge for LR and SVM. The grids were not extended because the Random Forest leads by at least 1.5 macro-F1 points, so the ranking cannot change.
- **Selection rule (Gate 4):** only models with validation High-Risk recall >= 0.92 qualify; the highest macro-F1 wins; chosen on validation, never on test. All three qualified; the Random Forest won.

## 6. Evaluation protocol [FIXED]

- **Train split:** fitting and 5-fold CV tuning.
- **Validation split:** model comparison, model selection, threshold decision and the bias analysis.
- **Test split:** used once, after the final model was frozen. **No decision was changed after seeing test results.**
- **Threshold (Gate 4 decision):** none. The default (largest predicted probability) is kept because validation High-Risk recall is 1.0000, above the 0.95 bar for changing it.
- Scalers and encoders are fitted only inside a scikit-learn `Pipeline` (no leakage). Seed from `src/config.py`.
- Metrics: accuracy, precision, recall, F1, confusion matrix, High-Risk recall, per-condition High-Risk recall, CV mean +/- SD.
- Numbers come from `results/*.json`, never retyped.

Final test result (frozen Random Forest, 17,366 children): accuracy 0.9865, macro-F1 0.9894, High-Risk recall 0.9987, High-Risk precision 0.9996. Confusion matrix (rows true High, Moderate, Low): [[2291, 0, 3], [0, 7154, 95], [1, 135, 7687]]. Validation and test agree to within 0.03 accuracy points.

## 7. Latency measurement [FIXED]

- Full single-patient path: answers -> tokens -> features -> probabilities -> confidence -> top-3 explanation.
- CPU only; 20 warm-up calls excluded; 200 timed calls for each of 5 patient profiles; library path and running FastAPI endpoint.
- Result (`results/latency.json`): library mean 36.8 ms, p95 45.1 ms, max 125.8 ms; API mean 42.9 ms, p95 56.5 ms, max 184.1 ms. Limit 2,000 ms.

## 8. Preprocessing [FIXED]

- Age <= 12 filter, risk-tier target, missing values, encoding, scaling.
- **Missing values:** none; absent evidence = 0. **Outliers:** no unbounded numeric features (age bounded, evidences binary, scale bounded), so documented rather than compared.
- **Strategy A:** one-hot encoding, no scaling. **Strategy B:** integer-valued answers as one ordinal column, other categorical values one-hot, StandardScaler on numeric columns only. Compared on validation with identical untuned models.
- **Result:** A and B tie (differences within about one patient). **Strategy B chosen** for fewer features (48 vs 58) and the best Random Forest F1 (0.9991 vs 0.9988).
- **Derived features** (computed from the form questions only): evidence_count, respiratory_count, age band (0-4, 5-8, 9-12).
- **Imbalance:** class weighting treated as a tuned hyperparameter; no SMOTE (interpolating binary symptom vectors creates impossible patients).
- **Lesson recorded:** a first feature matrix kept only whether a question was answered and dropped the chosen option, giving 61% High-Risk recall. A feasibility probe showed the information was present; the features were rebuilt at token level.

## 9. Interpretability [FIXED]

- **Global:** Random Forest feature importances, aggregated per question.
- **Per prediction, Logistic Regression:** coefficient x scaled value, answered questions only.
- **Per prediction, Random Forest (final):** occlusion. Each answered question is removed in turn and the drop in the predicted class's probability is measured; ties are broken by global importance. One batched prediction, no extra package.
- Latency including the explanation is in section 7.

## 10. Bias and ethics [FIXED]

- Groups: sex (F, M) and age bands 0-4, 5-8, 9-12. Metrics: accuracy, macro-F1, High-Risk recall per group, on the **validation** split (keeps the test split single-use).
- **No gap exceeded 5 percentage points.** Largest: 1.06 points in accuracy across age groups (age 9-12 is lowest). High-Risk recall is 100% in every group.
- **Mitigation tested:** sample weight x2 on the worst group (age 9-12). It did not help (that group's macro-F1 0.9856 -> 0.9853; overall 0.98975 -> 0.98966). **Not adopted**; the original frozen model is final. Results in `results/bias_validation.json`.
- Ethical risks discussed in the report: missed High-Risk children (3 of 2,294 on test), over-reliance, synthetic-data limits, uncalibrated confidence, "unticked = not present" usability risk, limited fairness attributes, privacy.

## 11. Interface and API [FIXED]

**Stack:** FastAPI + pydantic backend; plain HTML / CSS / JavaScript frontend using `fetch`. No database, no logging store, no Docker. The page is served by FastAPI at `http://127.0.0.1:8000/` (same origin).

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check and model name |
| `GET /schema` | Form definition generated from the model's own curated questions |
| `POST /predict` | Validated input -> risk category, confidence, probabilities, top-3 features, latency, model version, disclaimer |

- **Model features = form features.** The 24 curated evidences: E_4, E_12, E_32, E_33, E_40, E_54, E_65, E_66, E_91, E_112, E_129, E_130, E_134, E_151, E_166, E_181, E_183, E_190, E_194, E_203, E_209, E_212, E_214, E_219.
- The form is generated from the saved model's curated codes, so the form and model cannot drift.
- pydantic validates age (0-12), sex, unknown questions, answer types, option values and scale ranges. Follow-up questions (E_130, E_134) are only valid when their gate (E_129) is true. Invalid input returns HTTP 422 with a readable message.
- Unanswered means "not present" (DDXPlus stores only present evidences); the page says "tick everything that applies".
- Confidence is displayed as ">99%" at 0.995 or above and "<1%" below 0.005.
- Disclaimer shown at all times and returned by the API: "Decision-support tool only. This is not a medical diagnosis and must not replace clinical judgement."
- `src/predict.py` loads `models/final_model.joblib` by default and falls back to the baseline if it is missing; set `TRIAGE_MODEL` to choose another file.

## 12. Repository layout [FIXED]

```
AGENTS.md  DESIGN.md  README.md  requirements.txt  .gitignore
data/            raw and processed data (gitignored)
notebooks/       01_eda  02_preprocessing  03_evaluation
src/             config  data  features  pipeline  form_spec  grids
                 train_baseline  train  evaluate  bias  finalize  final_test
                 predict  benchmark  make_report
api/             main.py  schemas.py
frontend/        index.html  style.css  app.js
results/         tuning, evaluation, bias, latency JSON; figures/
models/          saved models (gitignored)
reports/         performance_summary.md (generated for junior medical staff)
```

- `04_bias.ipynb` was replaced by `src/bias.py` plus `results/bias_validation.json`.
- `features.py` is the notebook-comparison version of the feature code; `pipeline.py` is the production Strategy B pipeline used for training and serving. Merging them is optional future cleanup.
- Notebooks explore; `src/` holds the final logic. Every notebook passes Restart & Run All before commit.

## 13. Schedule and gates

| Gate | Work | Status |
|---|---|---|
| 1 | Repo, load, age filter, EDA | Done |
| 2 | Preprocessing, features, strategy comparison | Done |
| 3 | Thin end-to-end slice | Done |
| 4 | Tuning, validation comparison, single test evaluation, latency | Done |
| 5 | Explanations and bias analysis | Done |
| 6 | Integration, UI polish, demo rehearsal | **In progress** |
| - | Report, similarity check, viva prep | Report drafted; similarity check and viva prep pending |

## 14. Deliverables checklist

- [x] Modular, commented code (`src/`, `api/`, `frontend/`) with README
- [x] Trained final model and working interface with disclaimer
- [x] Generated performance report readable by junior medical staff (`reports/performance_summary.md`)
- [x] Written report drafted (figures to insert, appendices to complete)
- [ ] Similarity index <= 15%
- [ ] Live demo rehearsed: new patient entered live, prediction in <= 2 s, disclaimer visible
- [ ] Viva prep: why this model, why recall over precision, how explanations are computed, what bias was found and what was done about it

## 15. Rubric self-check (6 criteria x 3 marks)

| Criterion | Proficient requires | Evidence | Status |
|---|---|---|---|
| Preprocessing and features | All steps, >= 2 derived features, imbalance handled, >= 2 strategies compared by validation recall and F1 | Section 8, `notebooks/02_preprocessing.ipynb` | Done |
| Model implementation | >= 3 models each tuned with search + 5-fold CV, fixed seed, separate commented modules, README | `src/train.py`, `src/grids.py`, `results/tuning_*.json` | Done |
| Evaluation and constraints | All 3 constraints met on test, CV mean +/- SD, numeric justification per trade-off | `results/final_test_metrics.json`, `latency.json`, report section 5.3 | Done |
| Interpretability, bias, ethics | Top 3 per prediction, gaps > 5 pp identified, mitigation measured, ethics discussed | `src/predict.py`, `results/bias_validation.json`, report sections 5.7 and 7 | Done |
| Demo and viva | Live prediction <= 2 s with disclaimer, all viva questions correct | Stage 6 | Pending |
| Documentation and originality | All sections, figures match code, similarity <= 15%, sources cited | Report draft | Figures, appendices and similarity check pending |

## 16. Open items

1. **Stage 6:** UI polish, demo rehearsal with scripted patients, fresh-clone check, model file backup.
2. **Report:** insert the four figures and a screenshot, complete the highlighted appendices, run the similarity check.
3. **Viva preparation.**
4. Optional cleanup: merge `features.py` into `pipeline.py`.

Closed: Moderate/Low mapping (team-defined, severity-based); vaccination field (E_209); SVM implementation (linear + calibration); explanation method (occlusion for the forest); age groups (0-4, 5-8, 9-12); mitigation (tested, not adopted).
