# Pediatric Disease Risk Stratification

Decision-support system that predicts a risk category (High, Moderate, Low) for children aged 12 and under from age, sex and reported symptoms, built on the DDXPlus dataset. It returns a confidence score and the three answers that most influenced the result, and is intended as decision support only, not diagnosis.

AIC-301 Machine Learning, Complex Computing Problem, Fall 2026, Bahria University Islamabad.

## Results at a glance

Final model: Random Forest, evaluated once on the held-out test split (17,366 children).

| Constraint | Target | Result |
|---|---|---|
| High-Risk recall | at least 92% | **99.87%** (2,291 of 2,294) |
| Overall accuracy (3 tiers) | at least 85% | **98.65%** |
| Prediction latency, CPU only, including explanation | at most 2 s | **45 ms p95 (library), 56.5 ms p95 (API)** |

The data is synthetic and rule-generated, so these scores describe how well the model learned the simulator. They are not clinical performance. See `DESIGN.md` and the report for limitations.

## Status

| Stage | Description | State |
|---|---|---|
| 1 | Setup, data loading, age filter, EDA | Done |
| 2 | Preprocessing and feature engineering | Done |
| 3 | Thin end-to-end slice (API and form) | Done |
| 4 | Model tuning, validation comparison, single test evaluation | Done |
| 5 | Explanations and bias analysis | Done |
| 6 | Integration, UI polish, demo rehearsal | Done |

Design decisions and results are in [DESIGN.md](DESIGN.md). Rules for the coding agent are in [AGENTS.md](AGENTS.md).

## Dataset

DDXPlus, English version (synthetic, CC-BY):

- Download: https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585
- Documentation: https://github.com/mila-iqia/ddxplus
- Paper: Fansi Tchango et al., "DDXPlus: A New Dataset For Automatic Medical Diagnosis", NeurIPS 2022 Datasets and Benchmarks

Place these files in `data/raw/` (not tracked by git). The three patient files have no `.csv` extension; the code expects these names:

```
release_evidences.json
release_conditions.json
release_train_patients
release_validate_patients
release_test_patients
```

The official train, validation and test splits are used as provided. After filtering to age 12 or under: train 132,757, validation 17,110, test 17,366 rows, with 42 of the 49 conditions remaining.

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows
# source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

In VS Code, select the `.venv` interpreter and use it as the notebook kernel.

## Run the application

The trained model is not stored in git. With `models/final_model.joblib` present:

```bash
uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/ (the form) or http://127.0.0.1:8000/docs (interactive API docs). If `final_model.joblib` is missing, the app falls back to `models/baseline_lr.joblib`. Set the environment variable `TRIAGE_MODEL` to load a different model file.

## Reproduce the results

Run from the project root, in this order. Place the dataset files first (see Dataset).

```bash
python -m src.data                          # check loading, print the age-filter report
python -m src.train_baseline                # Stage 3 baseline -> models/baseline_lr.joblib

python -m src.train --model lr              # tuning, 5-fold CV -> models/tuned_lr.joblib, results/tuning_lr.json
python -m src.train --model svm             # about 4 min
python -m src.train --model rf              # about 13 min
python -m src.evaluate --split validation   # validation comparison -> results/validation_metrics.json

python -m src.bias --model tuned_rf         # bias analysis and mitigation test -> results/bias_validation.json
python -m src.finalize --source tuned_rf    # freeze -> models/final_model.joblib

python -m src.final_test                    # the ONE test evaluation -> results/final_test_metrics.json
python -m src.benchmark --url http://127.0.0.1:8000   # latency (start the API first) -> results/latency.json
python -m src.make_report                   # plain-language summary -> reports/performance_summary.md
```

Tuning takes about 22 minutes in total on a laptop. The seed is 42 everywhere. `src.final_test` refuses to run a second time unless `--force` is given, because the test split is used once.

## Notebooks

| Notebook | Content |
|---|---|
| `notebooks/01_eda.ipynb` | Exploratory analysis of the pediatric subset |
| `notebooks/02_preprocessing.ipynb` | Preprocessing strategies A and B compared |
| `notebooks/03_evaluation.ipynb` | Model comparison, confusion matrices, constraint check, bias tables, global importance |

Figures are saved to `results/figures/`. Bias analysis lives in `src/bias.py` and `results/bias_validation.json`. Notebooks never load the test split; they read `results/final_test_metrics.json`.

## Project layout

```
DESIGN.md  AGENTS.md  README.md  requirements.txt
data/         raw and processed data (not tracked)
notebooks/    exploration and report evidence
src/          config, data, features, pipeline, form_spec, grids, train_baseline, train,
              evaluate, bias, finalize, final_test, predict, benchmark, make_report
api/          FastAPI backend (main.py, schemas.py)
frontend/     HTML, CSS and JavaScript form
results/      tuning, evaluation, bias and latency outputs; figures/
models/       saved models (not tracked)
reports/      generated performance summary for medical staff
```

`src/pipeline.py` is the production feature pipeline (Strategy B) used for training and serving. `src/features.py` holds the notebook version used for the preprocessing comparison.

## Evaluation protocol

Tuning uses 5-fold stratified cross-validation on the train split. The validation split is used for model comparison, model selection and the bias analysis. The test split is used once, for the final evaluation, after the model was frozen. Moderate and Low risk tiers are assigned from the dataset's condition severity score (severity 3 or lower is Moderate, 4 or 5 is Low); the High tier is the six conditions in the brief.
