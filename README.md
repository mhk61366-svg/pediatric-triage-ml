# Pediatric Disease Risk Stratification

Decision-support system that predicts a risk category (High, Moderate, Low) for children aged 12 and under from age, sex and reported symptoms, built on the DDXPlus dataset. It returns a confidence score and the top contributing features, and is intended as decision support only, not diagnosis.

AIC-301 Machine Learning, Complex Computing Problem, Fall 2026, Bahria University Islamabad.

## Client constraints

| Constraint | Target |
|---|---|
| High-Risk recall | at least 92% |
| Overall accuracy | at least 85% |
| Prediction latency | at most 2 s per patient, CPU only |

High-Risk conditions: pneumonia, bronchiolitis, croup, whooping cough, epiglottitis, anaphylaxis.

## Status

| Stage | Description | State |
|---|---|---|
| 1 | Setup, data loading, age filter, EDA | Done |
| 2 | Preprocessing and feature engineering | Done |
| 3 | Thin end-to-end slice (API and form) | Done |
| 4 | Model tuning and evaluation | Done |
| 5 | Explanations and bias analysis | Done |
| 6 | Integration and demo | Not started |

Design decisions and open items are in [DESIGN.md](DESIGN.md). Rules for the coding agent are in [AGENTS.md](AGENTS.md).

## Dataset

DDXPlus, English version (synthetic, CC-BY):

- Download: https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585
- Documentation: https://github.com/mila-iqia/ddxplus
- Paper: Fansi Tchango et al., "DDXPlus: A New Dataset For Automatic Medical Diagnosis", NeurIPS 2022 Datasets and Benchmarks

Place these files in `data/raw/` (not tracked by git). The three patient files have no `.csv` extension; the code expects the names below.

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

## Usage

Check that the data loads and print the pediatric filter report (train and validation, plus post-filter counts for test):

```bash
python -m src.data
python -m src.train_baseline    # trains the baseline, saves models/baseline_lr.joblib
uvicorn api.main:app --reload   # then open http://127.0.0.1:8000/
python -m src.final_test
python -m src.benchmark
```

Exploratory analysis: `notebooks/01_eda.ipynb`. Figures are saved to `results/figures/`.

## Project layout

```
DESIGN.md  AGENTS.md  README.md  requirements.txt
data/         raw and processed data (not tracked)
notebooks/    exploration and report evidence
src/          pipeline code (config, data, features, train, evaluate, explain, predict, bias)
api/          FastAPI backend (planned)
frontend/     HTML, CSS and JavaScript form (planned)
results/      tuning outputs and figures
models/       saved models (not tracked)
reports/      generated reports
```

## Evaluation protocol

Tuning uses 5-fold cross-validation on the train split. The validation split is used for strategy comparison and threshold choice. The test split is used once, for the final evaluation.