# DESIGN.md — Pediatric Disease Risk Stratification System

Course: AIC-301 Machine Learning, Semester Design Project (CCP), Fall 2026
Deadline: **12 Dec 2026**
Status legend: **[FIXED]** decided · **[TBD-HAMAD]** I decide at the named gate · **[OPEN]** waiting on external info

---

## 1. What this project is

A decision-support tool for pediatric outpatient triage (illustrative PIMS Children's Hospital scenario). Input: age, sex, symptoms (and other health indicators the data supports). Output: a **risk category**, a **confidence score**, and the **top 3 contributing features**, with a visible disclaimer that this is decision support, not diagnosis.

The core of the work is a fair comparison of classical ML models under identical conditions, then selecting one that meets the client constraints with numeric justification.

## 2. Client constraints [FIXED]

| Constraint | Target | Where it is checked |
|---|---|---|
| High-Risk recall | ≥ 92% | Test split, final model |
| Overall accuracy | ≥ 85% | Test split, final model |
| Prediction latency | ≤ 2 s per patient, CPU only | Measured end to end (see §7) |
| Hardware | CPU only, no GPU dependency | Whole project |

High-Risk class = pneumonia, bronchiolitis, croup, whooping cough, epiglottitis, anaphylaxis.

## 3. Dataset [FIXED]

- DDXPlus (public, synthetic, ~1.3M records total). No real PIMS data.
- Filter to **age ≤ 12**.
- Use the **official train / validation / test splits**. Do not re-split.
- **Test split is touched exactly once**, in the final evaluation script (see §6).
- Check the post-filter class counts before any design decision depends on them. Some High-Risk conditions may be rare in this age range.
- Symptom/evidence fields are coded and some are multi-valued. They are parsed using the dataset's own metadata files.
- Vaccination status exists as E_209 (binary antecedent, 'Are your vaccinations up to date?'). It occurs in only 8 of 42   conditions (about 90% of Whooping cough). Kept as a model input; documented as a synthetic-data artifact
- After the age ≤ 12 filter: train 132,757 / validation 17,110 / test 17,366 rows. 42 of 49 conditions remain. High-Risk ≈ 13%. Bronchiolitis: 261 / 28 / 36 rows. Dataset: English version. DIFFERENTIAL_DIAGNOSIS and INITIAL_EVIDENCE are never used as features

## 4. Risk categories

- **High:** defined in the brief (§2).
- **Moderate / Low:** **[OPEN]** — the brief's Pediatric Risk Categories section is missing from the version I have. This section is not written until the instructor's updated document arrives. No mapping is assumed in the meantime.
- Until the mapping exists, EDA may proceed on High vs. everything else only.
- Target = risk tier derived from PATHOLOGY. Development uses High vs Other until the instructor's mapping arrives; the mapping is one dict in config.py. If there is no reply by 4 Dec, draft a mapping from the severity field and mark it as an assumption.
- High-Risk recall is measured on the collapsed High tier. Per-disease recall for the six conditions is a required secondary analysis. Bronchiolitis is fragile (28 validation / 36 test cases)
- Provisional mapping (severity-based) used for development. Feasibility probe on validation: curated features reach ~98.7% 3-tier accuracy and 100% High-Risk recall.

## 5. Models [FIXED as initial choice]

| Model | Why it is here | Known risk |
|---|---|---|
| Logistic Regression | Interpretable baseline, fast | May under-fit non-linear symptom interactions |
| Random Forest | Strong accuracy, native feature importance | Per-prediction explanation needs an extra method; latency with many trees |
| SVM | Strong margin-based classifier | Slow to train on large data; probability estimates cost extra |

- All three are trained on identical splits with the same seed and the same preprocessing.
- Each is tuned with grid or random search plus **5-fold CV**.
- **SVM implementation** (kernel SVC vs. linear SVM + calibration) **[TBD-HAMAD]** — decided at Gate 4 after measuring training time.
- **Fallback rule:** if SVM cannot be trained within a workable time on a stratified subsample, or breaks the 2 s limit, replace it with another model from the allowed list (Decision Tree or KNN). This is my decision, recorded here with the evidence. The final selection is made on results, not on this initial list.

## 6. Evaluation protocol [FIXED]

- **Train split:** fitting and 5-fold CV tuning. Searches may run on a stratified subsample for speed; the chosen configuration is then refit on the full training split.
- **Validation split:** comparing preprocessing strategies, choosing the decision threshold, and any model-selection decision.
- **Test split:** used once, after the final model, threshold, and mitigation are frozen. No decision may be changed after seeing test results without recording that this happened.
- Fit scalers and encoders only inside a sklearn `Pipeline` (no leakage).
- Fixed random seed from `src/config.py`.
- Metrics for every model: accuracy, precision, recall, F1, confusion matrix. Plus High-Risk recall explicitly, and CV mean ± SD.
- Tuning results saved to `results/*.json`. Report numbers are taken from those files, never retyped.

## 7. Latency measurement [FIXED]

- Measure the full single-patient path: raw input → preprocessing → prediction → confidence → top-3 explanation.
- CPU only. Warm-up runs excluded. Report mean and p95 over repeated runs.
- Measured both in the library path and through the FastAPI endpoint.

## 8. Preprocessing

Required steps [FIXED]: age ≤ 12 filter, risk-category mapping (blocked on §4 for Moderate/Low)
A: one-hot, no scaling. B: ordinal for ordered categoricals + one-hot for the rest, StandardScaler on numeric columns only. Compared on validation High-Risk recall and F1, default hyperparameters; SVM on a subsample." Derived features: "evidence count, age band, respiratory-symptom count." Imbalance: "class_weight='balanced' plus threshold tuning; no SMOTE." Add "Outliers: no unbounded numeric features, documented not compared. Missing values: none; absent evidence = 0.
- Strategy B chosen. A and B tie on validation (differences within about one patient); B selected for fewer features (48 vs 58) and best RF F1

## 9. Interpretability [FIXED requirements, method TBD]

- Global feature importance for the final model.
- Top 3 contributing features for each individual prediction.
- Explanation method depends on the final model (**[TBD-HAMAD]**, Gate 5) and must fit inside the latency budget.

## 10. Bias and ethics

- Report recall and F1 **separately by sex and by at least 2 age groups**.
- Age-group boundaries **[TBD-HAMAD]** — set after EDA from the actual counts.
- Identify every gap larger than **5 percentage points**.
- Apply **at least 1 mitigation** and measure its effect with before/after numbers.
- Discuss ethical risks: missed High-Risk cases, over-reliance on the tool, limits of synthetic data.

## 11. Interface and API

**Stack:** FastAPI + pydantic backend; plain HTML / CSS / JavaScript frontend using `fetch`. No database, no logging store, no Docker for this project.

**Input form:** a curated fixed set of the most relevant symptoms plus age and sex. The curated symptom list and selection criteria are **[TBD-HAMAD]** (Gate 2, from EDA). The form schema is generated from the same list the model uses, so the frontend and backend cannot drift.

**Proposed endpoints:**

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /schema` | Returns the form fields (symptoms, age range, sex options) |
| `POST /predict` | Validated input → risk category, confidence, top-3 features, disclaimer, latency |

- pydantic validates age range, sex values, and symptom fields. Invalid input returns a clear error.
- CORS configured for the local frontend.
- Disclaimer shown on the page and returned in the API response: *"Decision-support tool only. Not a medical diagnosis."*
- Build a **thin end-to-end slice early** (baseline model → endpoint → minimal form) so the `fetch` integration is proven before the final model is ready.
- Model features = form features. "E_112", "E_12", "E_129", "E_130", "E_134", "E_151", "E_166", "E_181", "E_183", "E_190", "E_194", "E_203", "E_209", "E_212", "E_214",  "E_219", "E_32", "E_33", "E_4", "E_40", "E_54", "E_65", "E_66", "E_91",

## 12. Repository layout

```
AGENTS.md  DESIGN.md  README.md  requirements.txt  .gitignore
data/            raw and processed data (gitignored)
notebooks/       01_eda  02_preprocessing  03_evaluation  04_bias
src/             config  data  features  train  evaluate  explain  predict  bias
api/             main.py  schemas.py
frontend/        index.html  style.css  app.js
results/         tuning and evaluation outputs (json, figures)
models/          saved models (gitignored if large)
reports/         generated performance report, final report material
```

Notebooks explore; `src/` holds the final logic. A notebook never holds the only copy of pipeline code. Every notebook must pass Restart & Run All before commit.

## 13. Schedule and gates

Today is 1 Dec; submission is 12 Dec. Dates are targets.

| Dates | Work | Gate (agent stops; I review) |
|---|---|---|
| 1–2 Dec | Repo, env, load, age filter, EDA | **Gate 1:** counts, distributions, vaccination-field check |
| 3–4 Dec | Preprocessing, derived features, strategy comparison | **Gate 2:** I pick strategies, features, symptom list |
| 4–5 Dec | Thin end-to-end slice (baseline, endpoint, minimal form) | **Gate 3:** `fetch` works end to end |
| 5–7 Dec | Tune 3 models, 5-fold CV, threshold, latency | **Gate 4:** I approve grids; test split touched once |
| 7–8 Dec | Explanations, bias analysis, mitigation | **Gate 5:** gaps and mitigation reviewed |
| 9 Dec | Swap final model into API, polish UI | **Gate 6:** live demo under 2 s |
| 10–11 Dec | Report, similarity check, viva prep | Done |
| 12 Dec | Submit | — |

Keep one day of slack. 5-fold CV on a large dataset is slow.

## 14. Deliverables checklist

- [ ] Modular, commented code (`src/`, `api/`, `frontend/`) with README
- [ ] Trained final model and working interface with disclaimer
- [ ] Generated performance report readable by junior medical staff
- [ ] Written report: problem, dataset, method, results, model selection, bias, conclusion, with tables and figures that match code output; all external code and sources cited
- [ ] Similarity index ≤ 15%
- [ ] Live demo: new patient entered live, prediction in ≤ 2 s, disclaimer visible
- [ ] Viva prep: why this model, why recall over precision, how explanations are computed, what bias was found and what was done about it

## 15. Rubric self-check (6 criteria × 3 marks)

| Criterion | Proficient requires |
|---|---|
| Preprocessing and features | All steps, ≥ 2 derived features, imbalance handled, ≥ 2 strategies compared by validation recall and F1 |
| Model implementation | ≥ 3 models each tuned with search + 5-fold CV, fixed seed, separate commented modules, README |
| Evaluation and constraints | All 3 constraints met on test, CV mean ± SD, justification with numbers per trade-off |
| Interpretability, bias, ethics | Top 3 per prediction, gaps > 5 pp identified, mitigation measured, ethics discussed |
| Demo and viva | Live prediction ≤ 2 s with disclaimer, all 4 viva questions correct |
| Documentation and originality | All sections, figures match code, similarity ≤ 15%, sources cited |

## 16. Open items

1. Moderate / Low risk-tier mapping — waiting for the updated brief
2. Submission format, individual vs. group, viva date/format — not in the brief
3. High-Risk recall measured on the collapsed High tier; per-disease recall for all six conditions reported as secondary analysis (Bronchiolitis: 28 validation / 36 test cases). I
4. ethics/report note: ~4% duplicate profiles within train; 4.4% of validation rows match a train row
5. SVM implementation and fallback — Gate 4
6. Derived features, imbalance method, two strategies, symptom list — Gate 2
7. Age-group boundaries — after EDA
8. Explanation method — Gate 5
