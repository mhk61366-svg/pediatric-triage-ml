# AGENTS.md — Rules for the coding agent

Read `DESIGN.md` first. It is the source of truth for scope, constraints, and which decisions are still open. If this file and `DESIGN.md` conflict, stop and ask.

## Project in one paragraph

Pediatric disease risk triage on the DDXPlus dataset (age ≤ 12). Compare classical ML models (initially Logistic Regression, Random Forest, SVM) under identical conditions, pick one that meets: High-Risk recall ≥ 92%, accuracy ≥ 85%, prediction latency ≤ 2 s, CPU only. Serve it through FastAPI + pydantic with a plain HTML/CSS/JS frontend. The owner is Hamad. He reviews and decides at every gate.

## How you work: one step, then stop

1. State the single step you are about to do and which files you will touch.
2. Implement only that step.
3. Print evidence (see "Evidence to print").
4. **Stop and wait.** Do not continue to the next step, the next stage, or "obvious" follow-ups.

Never chain steps. Never refactor files outside the current step. If you think something outside scope needs changing, say so and wait.

## Decisions reserved for Hamad

Do **not** decide or assume any of these. Propose options with evidence if asked, then wait:

- The two preprocessing strategies to compare
- Derived features
- Class-imbalance method
- The curated symptom list for the interface
- Hyperparameter grids and search ranges
- Decision thresholds
- Age-group boundaries for bias analysis
- Bias mitigation method
- Explanation method
- The final model
- Moderate/Low risk-tier mapping (blocked until the instructor's updated brief; do not invent one)
- Any dependency not already in `requirements.txt`

If a placeholder in `DESIGN.md` is marked `[TBD-HAMAD]` or `[OPEN]`, it is reserved.

## Data discipline (hard rules)

- Use the **official DDXPlus train / validation / test splits**. Never re-split.
- **Never read, load, or evaluate on the test split** except in `src/evaluate.py` when Hamad explicitly runs the final evaluation. Notebooks and tuning scripts must not touch it.
- Tuning and model/strategy decisions use the train split (5-fold stratified CV) and the validation split only.
- Fit scalers, encoders, and imputers **only inside a sklearn `Pipeline`**, fitted on training data only.
- All randomness uses the seed from `src/config.py`. No magic numbers or hard-coded paths in code; put them in `config.py`.
- Do not fabricate data. If a field (e.g. vaccination status) does not exist in the dataset, report that and stop.
- No GPU libraries. CPU only.

## Evidence to print after every data step

After any load, filter, transformation, or split:

- Shapes before and after
- Class counts and percentages per risk tier (and per disease where relevant)
- Counts by sex and by age (or age group)
- Null counts
- A few sample rows

After any model step: train and validation metrics side by side, High-Risk recall, confusion matrix, wall-clock time.

Show numbers, not summaries like "looks good".

## Code standards

- Python 3.10+, type hints, docstring on every function and module, comments that explain *why*.
- Separate modules: `config`, `data`, `features`, `train`, `evaluate`, `explain`, `predict`, `bias` under `src/`.
- Small functions, no copy-pasted blocks, no unused code.
- Print or log nothing sensitive; there is no database and no logging store in this project.
- Pin versions in `requirements.txt`. Ask before adding a package.
- Do not run `git commit` or `git push`. Hamad commits.

## Notebook rules

- Notebooks (`notebooks/`) are for exploration and for producing report evidence: EDA, strategy comparison, evaluation figures, bias analysis.
- Once a step is decided, move the function into `src/` and import it into the notebook. A notebook must never hold the only copy of pipeline logic.
- Keep cells small. Show intermediate outputs.
- Notebooks must pass **Restart & Run All** before Hamad commits. Run it and report the result.
- Save every figure used in the report to `results/figures/` with a descriptive filename.

## Tuning scripts

- Tuning is a parameterized script in `src/train.py`. The search grid lives in a config file that Hamad edits.
- Searches may use a stratified subsample for speed. The chosen configuration is refit on the full training split.
- Save results to `results/*.json` (best params, CV mean ± SD, timings). The report reads from these files; numbers are never retyped.
- Long runs should be runnable in the background. Print progress and expected duration before starting.

## API and frontend rules

- Backend: FastAPI + pydantic in `api/`. Endpoints per `DESIGN.md` §11: `GET /health`, `GET /schema`, `POST /predict`.
- Input validation in pydantic (age range, sex values, symptom fields). Return clear errors on invalid input.
- The form schema is generated from the same symptom list the model uses.
- Responses include risk category, confidence, top-3 features, latency, and the disclaimer text.
- Frontend: plain HTML, CSS, vanilla JavaScript with `fetch`. No frameworks, no build step.
- The decision-support disclaimer must be visible on the page at all times.
- Do not add a database, authentication, Docker, or logging storage.

## Stages and the files each may touch

| Stage | Scope | You may touch |
|---|---|---|
| 1. Setup + EDA | Repo skeleton, load, age filter, EDA | `src/config.py`, `src/data.py`, `notebooks/01_eda` |
| 2. Preprocessing | Features, encoding, scaling, strategy comparison | `src/features.py`, `notebooks/02_preprocessing` |
| 3. Thin slice | Baseline model, endpoint, minimal form | `src/predict.py`, `api/`, `frontend/` |
| 4. Tuning + evaluation | 3 models, 5-fold CV, threshold, latency | `src/train.py`, `src/evaluate.py`, `results/` |
| 5. Explainability + bias | Top-3 features, group metrics, mitigation | `src/explain.py`, `src/bias.py`, `notebooks/03_evaluation`, `notebooks/04_bias` |
| 6. Integration | Final model in API, UI polish | `api/`, `frontend/`, `src/predict.py` |

Each stage ends at a gate. Do not start the next stage until Hamad says so.

## When to stop and ask

Stop and ask rather than guess when:

- A required decision is on the reserved list above
- A data field is missing or ambiguous
- A result is surprisingly good (possible leakage) or surprisingly bad
- Latency is within 20% of the 2 s limit
- You need to touch a file outside the current stage
- Anything in `DESIGN.md` seems wrong or contradictory

## Reporting format

End every step with:

1. **Done:** what changed (files and functions)
2. **Evidence:** the printed numbers
3. **Concerns:** anything suspicious, with specifics
4. **Awaiting:** the exact decision or approval you need from Hamad
