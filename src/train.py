"""Hyperparameter tuning script for Stage 4 pediatric triage models.

Supports ``--smoke`` (5,000-row, 2-fold, 2-candidate verification writing no
files) and ``--model {lr,rf,svm}`` (full CV search on TRAIN split, refit on
full TRAIN, and save model + tuning JSON). Validation and test splits are never
loaded here.

Run from the project root:
    python -m src.train --smoke
    python -m src.train --model lr
"""

from __future__ import annotations

import argparse
import datetime
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    HIGH_RISK_CONDITIONS,
    MAX_AGE,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    RISK_TIER_MAP,
)
from src.data import filter_pediatric, load_evidences, load_train_patients
from src.features import FINAL_CURATED_FEATURE_CODES, RESPIRATORY_KEYWORDS
from src.grids import (
    CV_FOLDS,
    LR_MAX_ITER,
    LR_PARAM_GRID,
    N_ITER,
    RF_PARAM_GRID,
    SCORING,
    SEARCH_SUBSAMPLE,
    SVM_CALIBRATION_CV,
    SVM_CALIBRATION_METHOD,
    SVM_CLASS_WEIGHT,
    SVM_MAX_ITER,
    SVM_PARAM_GRID,
)
from src.pipeline import age_band, build_pipeline, respiratory_codes_from

SEED: int = RANDOM_SEED
FEATURE_COLUMNS: tuple[str, ...] = ("AGE", "SEX", "EVIDENCES")
SMOKE_ROWS: int = 5000
SMOKE_FOLDS: int = 2
SMOKE_CANDIDATES: int = 2
SEARCH_BATCH_SIZE: int = 2
REFIT_METRIC: str = "macro_f1"

@dataclass(frozen=True)
class ModelSpec:
    """Configuration bundle describing one candidate model family."""
    key: str
    label: str
    search_type: str
    param_grid: dict[str, list[Any]]
    n_iter: int | None
    subsample_size: int | None

def derive_risk_target(df: pd.DataFrame) -> pd.Series:
    """Map PATHOLOGY labels to risk tiers using ``RISK_TIER_MAP``."""
    assert all(RISK_TIER_MAP[c] == "High" for c in HIGH_RISK_CONDITIONS), (
        "Every High-Risk condition must map to 'High'."
    )
    y = df["PATHOLOGY"].map(RISK_TIER_MAP)
    if y.isna().any():
        missing = sorted(df.loc[y.isna(), "PATHOLOGY"].unique())
        raise ValueError(f"RISK_TIER_MAP is missing conditions: {missing}")
    return y

def load_train_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load and filter the TRAIN split only, returning features and target."""
    raw_train = load_train_patients()
    ped_train = filter_pediatric(raw_train, max_age=MAX_AGE)

    X_train = ped_train[list(FEATURE_COLUMNS)].copy()
    y_train = derive_risk_target(ped_train)

    assert not X_train.isna().any().any(), "Unexpected NaN values in X_train."
    assert not y_train.isna().any(), "Unexpected NaN values in y_train."

    _print_train_evidence(raw_train.shape, ped_train, X_train, y_train)
    return X_train, y_train


def _print_train_evidence(
    raw_shape: tuple[int, int],
    ped_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """Print AGENTS.md data-step evidence for the loaded TRAIN split."""
    n_rows = len(ped_df)
    print("=== TRAIN Split Loaded (Pediatric Filter) ===")
    print(f"Shape before filter: {raw_shape} | Shape after filter: {ped_df.shape}")
    print(f"Feature matrix shape: {X_train.shape} | Target length: {len(y_train)}")

    tier_counts = y_train.value_counts()
    print("Risk tier counts:")
    for tier in ("High", "Moderate", "Low"):
        cnt = int(tier_counts.get(tier, 0))
        print(f"  {tier}: {cnt} ({cnt / n_rows * 100.0:.2f}%)")

    sex_counts = ped_df["SEX"].value_counts()
    sex_summary = ", ".join(
        f"{sex}={int(cnt)} ({cnt / n_rows * 100.0:.2f}%)"
        for sex, cnt in sex_counts.items()
    )
    print(f"Sex counts: {sex_summary}")

    bands = ped_df["AGE"].map(age_band).value_counts()
    band_summary = ", ".join(
        f"{band}={int(bands.get(band, 0))} ({bands.get(band, 0) / n_rows * 100.0:.2f}%)"
        for band in ("0-4", "5-8", "9-12")
    )
    print(f"Age band counts: {band_summary}")
    print(f"Null counts: X={int(X_train.isna().sum().sum())}, y={int(y_train.isna().sum())}")
    print("Sample rows (first 2):")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(ped_df[["AGE", "SEX", "PATHOLOGY"]].head(2))


def load_feature_metadata() -> tuple[tuple[str, ...], dict[str, dict[str, str]], tuple[str, ...]]:
    """Load curated evidence metadata and respiratory codes from raw JSON."""
    evidences = load_evidences()
    codes = tuple(FINAL_CURATED_FEATURE_CODES)
    meta = {
        code: {
            "data_type": evidences[code].get("data_type", "B"),
            "question_en": evidences[code].get("question_en", ""),
        }
        for code in codes
    }
    resp_codes = respiratory_codes_from(meta, RESPIRATORY_KEYWORDS)
    return codes, meta, resp_codes


def build_classifier(model_key: str, seed: int = SEED) -> Any:
    """Instantiate one classifier with ``n_jobs=1`` so search owns parallelism."""
    if model_key == "lr":
        # sklearn >=1.8 deprecated LogisticRegression(n_jobs=...) and runs single-threaded by default.
        return LogisticRegression(max_iter=LR_MAX_ITER, random_state=seed)
    if model_key == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=1)
    if model_key == "svm":
        # LinearSVC is wrapped in CalibratedClassifierCV for probability outputs
        # required by downstream confidence reporting and threshold tuning.
        base_svc = LinearSVC(
            class_weight=SVM_CLASS_WEIGHT,
            max_iter=SVM_MAX_ITER,
            random_state=seed,
        )
        return CalibratedClassifierCV(
            estimator=base_svc,
            method=SVM_CALIBRATION_METHOD,
            cv=SVM_CALIBRATION_CV,
            n_jobs=1,
        )
    raise ValueError(f"Unknown model key: {model_key!r}")


def get_model_specs() -> list[ModelSpec]:
    """Return the three model search specifications read from ``src.grids``."""
    return [
        ModelSpec(
            key="lr",
            label="Logistic Regression",
            search_type="grid",
            param_grid=LR_PARAM_GRID,
            n_iter=None,
            subsample_size=SEARCH_SUBSAMPLE["lr"],
        ),
        ModelSpec(
            key="rf",
            label="Random Forest",
            search_type="random",
            param_grid=RF_PARAM_GRID,
            n_iter=N_ITER,
            subsample_size=SEARCH_SUBSAMPLE["rf"],
        ),
        ModelSpec(
            key="svm",
            label="Linear SVM (Calibrated)",
            search_type="grid",
            param_grid=SVM_PARAM_GRID,
            n_iter=None,
            subsample_size=SEARCH_SUBSAMPLE["svm"],
        ),
    ]


def build_model_pipeline(
    model_key: str,
    codes: tuple[str, ...],
    meta: dict[str, dict[str, str]],
    resp_codes: tuple[str, ...],
    seed: int = SEED,
) -> Pipeline:
    """Build a fresh full preprocessing + classifier pipeline for ``model_key``."""
    classifier = build_classifier(model_key, seed=seed)
    return build_pipeline(codes, meta, resp_codes, classifier=classifier, seed=seed)


def build_scoring() -> dict[str, Any]:
    """Return multi-metric CV scoring dict refitted on macro F1."""
    return {
        "macro_f1": SCORING,
        "high_recall": make_scorer(
            recall_score,
            labels=["High"],
            average="macro",
            zero_division=0,
        ),
    }


def build_cv(n_splits: int = CV_FOLDS, seed: int = SEED) -> StratifiedKFold:
    """Create a deterministic stratified CV splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    n_rows: int,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.Series]:
    """Draw a deterministic stratified subsample of ``n_rows`` rows."""
    if n_rows >= len(X):
        return X, y
    X_sub, _, y_sub, _ = train_test_split(
        X,
        y,
        train_size=n_rows,
        stratify=y,
        random_state=seed,
    )
    return X_sub, y_sub

def _full_candidate_count(spec: ModelSpec) -> int:
    """Return the number of hyperparameter candidates evaluated in full search."""
    if spec.search_type == "random":
        assert spec.n_iter is not None
        return spec.n_iter
    return len(ParameterGrid(spec.param_grid))

def _smoke_grid(param_grid: dict[str, list[Any]], limit: int) -> list[dict[str, list[Any]]]:
    """Select the first ``limit`` candidate combinations as single-point grids."""
    combos = list(ParameterGrid(param_grid))[:limit]
    return [{param: [val] for param, val in combo.items()} for combo in combos]

def build_search(
    spec: ModelSpec,
    pipeline: Pipeline,
    cv: StratifiedKFold,
    scoring: dict[str, Any],
    smoke: bool = False,
    seed: int = SEED,
) -> GridSearchCV | RandomizedSearchCV:
    """Construct the CV search object, parallelising at the search level."""
    if spec.search_type == "grid":
        grid: Any = _smoke_grid(spec.param_grid, SMOKE_CANDIDATES) if smoke else spec.param_grid
        return GridSearchCV(
            estimator=pipeline,
            param_grid=grid,
            scoring=scoring,
            refit=REFIT_METRIC,
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
        )
    if spec.search_type == "random":
        n_iter = SMOKE_CANDIDATES if smoke else (spec.n_iter or N_ITER)
        return RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=spec.param_grid,
            n_iter=n_iter,
            scoring=scoring,
            refit=REFIT_METRIC,
            cv=cv,
            n_jobs=-1,
            random_state=seed,
            return_train_score=False,
        )
    raise ValueError(f"Unsupported search_type: {spec.search_type!r}")

def run_smoke() -> None:
    """Run a 5,000-row, 2-fold, 2-candidate smoke test across all three models.
    Writes no files to disk and prints a rough full-runtime estimate per model.
    """
    X_train, y_train = load_train_data()
    n_full_train = len(X_train)
    codes, meta, resp_codes = load_feature_metadata()
    print(f"\nCurated codes: {len(codes)} | Respiratory codes: {len(resp_codes)}")

    X_smoke, y_smoke = _stratified_subsample(X_train, y_train, SMOKE_ROWS, seed=SEED)
    print(
        f"\n=== Smoke Test: {len(X_smoke)} stratified rows, "
        f"{SMOKE_FOLDS}-fold CV, {SMOKE_CANDIDATES} candidates/model (n_jobs=-1) ==="
    )

    cv = build_cv(n_splits=SMOKE_FOLDS, seed=SEED)
    scoring = build_scoring()

    for spec in get_model_specs():
        pipeline = build_model_pipeline(spec.key, codes, meta, resp_codes, seed=SEED)
        search = build_search(spec, pipeline, cv, scoring, smoke=True, seed=SEED)

        t0 = time.perf_counter()
        search.fit(X_smoke, y_smoke)
        wall_sec = time.perf_counter() - t0

        smoke_fits = SMOKE_CANDIDATES * SMOKE_FOLDS
        sec_per_fit_wall = wall_sec / smoke_fits
        mean_worker_fit = float(np.mean(search.cv_results_["mean_fit_time"]))

        best_idx = int(search.best_index_)
        best_f1_mean = float(search.cv_results_["mean_test_macro_f1"][best_idx])
        best_f1_std = float(search.cv_results_["std_test_macro_f1"][best_idx])
        best_rec_mean = float(search.cv_results_["mean_test_high_recall"][best_idx])
        best_rec_std = float(search.cv_results_["std_test_high_recall"][best_idx])

        full_candidates = _full_candidate_count(spec)
        target_rows = (
            min(n_full_train, spec.subsample_size)
            if spec.subsample_size is not None
            else n_full_train
        )
        size_ratio = target_rows / len(X_smoke)
        est_full_sec = sec_per_fit_wall * full_candidates * CV_FOLDS * size_ratio

        print(f"\n--- {spec.label} ({spec.key}) ---")
        print(
            f"Smoke wall-clock: {wall_sec:.2f}s | "
            f"Seconds per fit (wall): {sec_per_fit_wall:.2f}s | "
            f"Mean single-worker fit: {mean_worker_fit:.2f}s"
        )
        print(f"Best params (smoke): {search.best_params_}")
        print(
            f"Best CV macro_f1: {best_f1_mean:.4f} +/- {best_f1_std:.4f} | "
            f"Best CV high_recall: {best_rec_mean:.4f} +/- {best_rec_std:.4f}"
        )
        print(
            f"[ESTIMATE] Rough full-search runtime: ~{est_full_sec:.1f}s "
            f"(~{est_full_sec / 60.0:.1f} min) "
            f"[{sec_per_fit_wall:.2f}s/fit x {full_candidates} candidates x "
            f"{CV_FOLDS} folds x {size_ratio:.2f}x size ratio ({target_rows} rows)]"
        )


def _to_json_safe(value: Any) -> Any:
    """Convert numpy scalars/arrays into JSON-serializable Python primitives."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _candidate_list(spec: ModelSpec, seed: int = SEED) -> list[dict[str, Any]]:
    """Expand the configured grid or randomized sampler into concrete candidates."""
    if spec.search_type == "grid":
        return [dict(c) for c in ParameterGrid(spec.param_grid)]
    if spec.search_type == "random":
        n_iter = spec.n_iter or N_ITER
        return [dict(c) for c in ParameterSampler(spec.param_grid, n_iter=n_iter, random_state=seed)]
    raise ValueError(f"Unsupported search_type: {spec.search_type!r}")


def _warn_grid_edges(
    param_grid: dict[str, list[Any]],
    best_params: dict[str, Any],
) -> list[str]:
    """Check whether any numeric best hyperparameter sits on its grid boundary."""
    warnings: list[str] = []
    for param, values in param_grid.items():
        numeric_vals = [
            v for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if len(set(numeric_vals)) < 2:
            continue
        best_val = best_params.get(param)
        if not isinstance(best_val, (int, float)) or isinstance(best_val, bool):
            continue
        low, high = min(numeric_vals), max(numeric_vals)
        has_none = any(v is None for v in values)
        if best_val == low:
            warnings.append(
                f"[WARNING] Best {param}={best_val!r} sits on the lower edge of grid {values}."
            )
        elif best_val == high and not has_none:
            warnings.append(
                f"[WARNING] Best {param}={best_val!r} sits on the upper edge of grid {values}."
            )
    return warnings


def run_model_tuning(model_key: str) -> None:
    """Run full CV hyperparameter tuning on TRAIN and refit the winner on full TRAIN."""
    specs = {spec.key: spec for spec in get_model_specs()}
    if model_key not in specs:
        raise ValueError(f"Unknown model {model_key!r}; expected one of {sorted(specs)}")
    spec = specs[model_key]

    X_train, y_train = load_train_data()
    codes, meta, resp_codes = load_feature_metadata()
    print(f"\nCurated codes: {len(codes)} | Respiratory codes: {len(resp_codes)}")

    if spec.subsample_size is not None and spec.subsample_size < len(X_train):
        X_search, y_search = _stratified_subsample(
            X_train, y_train, spec.subsample_size, seed=SEED
        )
    else:
        X_search, y_search = X_train, y_train

    candidates = _candidate_list(spec, seed=SEED)
    n_candidates = len(candidates)
    total_fits = n_candidates * CV_FOLDS
    cv = build_cv(n_splits=CV_FOLDS, seed=SEED)
    scoring = build_scoring()

    print(
        f"\n=== Tuning {spec.label} ({spec.key}) ===\n"
        f"Search rows: {len(X_search)} (full train: {len(X_train)}, "
        f"SEARCH_SUBSAMPLE={spec.subsample_size}) | "
        f"Candidates: {n_candidates} | CV folds: {CV_FOLDS} ({total_fits} fits) | n_jobs=-1"
    )

    candidate_records: list[dict[str, Any]] = []
    best_so_far_f1 = -1.0
    best_so_far_rec = 0.0
    n_batches = (n_candidates + SEARCH_BATCH_SIZE - 1) // SEARCH_BATCH_SIZE

    search_t0 = time.perf_counter()
    for batch_idx in range(n_batches):
        start = batch_idx * SEARCH_BATCH_SIZE
        end = min(start + SEARCH_BATCH_SIZE, n_candidates)
        batch = candidates[start:end]
        batch_grid = [{k: [v] for k, v in cand.items()} for cand in batch]

        pipeline = build_model_pipeline(spec.key, codes, meta, resp_codes, seed=SEED)
        batch_search = GridSearchCV(
            estimator=pipeline,
            param_grid=batch_grid,
            scoring=scoring,
            refit=False,
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
        )

        batch_t0 = time.perf_counter()
        batch_search.fit(X_search, y_search)
        batch_sec = time.perf_counter() - batch_t0
        elapsed = time.perf_counter() - search_t0

        cv_res = batch_search.cv_results_
        for i in range(len(batch)):
            f1_mean = float(cv_res["mean_test_macro_f1"][i])
            f1_std = float(cv_res["std_test_macro_f1"][i])
            rec_mean = float(cv_res["mean_test_high_recall"][i])
            rec_std = float(cv_res["std_test_high_recall"][i])
            candidate_records.append({
                "candidate_index": start + i,
                "params": _to_json_safe(cv_res["params"][i]),
                "macro_f1_mean": f1_mean,
                "macro_f1_std": f1_std,
                "high_recall_mean": rec_mean,
                "high_recall_std": rec_std,
                "mean_fit_time": float(cv_res["mean_fit_time"][i]),
                "mean_score_time": float(cv_res["mean_score_time"][i]),
            })
            if f1_mean > best_so_far_f1:
                best_so_far_f1 = f1_mean
                best_so_far_rec = rec_mean

        print(
            f"[Batch {batch_idx + 1}/{n_batches}] candidates {start + 1}-{end}/{n_candidates} "
            f"done in {batch_sec:.2f}s (total {elapsed:.2f}s) | "
            f"best so far macro_f1={best_so_far_f1:.4f}, high_recall={best_so_far_rec:.4f}"
        )

    search_seconds = time.perf_counter() - search_t0
    best_record = max(candidate_records, key=lambda rec: rec["macro_f1_mean"])
    best_params = best_record["params"]

    # Refit the winning hyperparameter configuration on the FULL training split.
    print(f"\nRefitting winning {spec.label} config on full TRAIN ({len(X_train)} rows)...")
    final_pipeline = build_model_pipeline(spec.key, codes, meta, resp_codes, seed=SEED)
    final_pipeline.set_params(**best_params)
    refit_t0 = time.perf_counter()
    final_pipeline.fit(X_train, y_train)
    refit_seconds = time.perf_counter() - refit_t0
    total_seconds = search_seconds + refit_seconds

    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path: Path = MODELS_DIR / f"tuned_{spec.key}.joblib"
    results_path: Path = RESULTS_DIR / f"tuning_{spec.key}.json"

    joblib.dump(
        {
            "pipeline": final_pipeline,
            "meta": {
                "name": f"tuned_{spec.key}",
                "trained": timestamp,
                "sklearn": sklearn.__version__,
                "seed": SEED,
                "classes": list(final_pipeline.classes_),
                "best_params": best_params,
                "cv_macro_f1_mean": round(best_record["macro_f1_mean"], 4),
                "cv_macro_f1_std": round(best_record["macro_f1_std"], 4),
                "cv_high_recall_mean": round(best_record["high_recall_mean"], 4),
                "cv_high_recall_std": round(best_record["high_recall_std"], 4),
                "train_rows": len(X_train),
                "search_rows": len(X_search),
                "subsample_size": spec.subsample_size,
                "fit_seconds": round(total_seconds, 2),
            },
        },
        model_path,
    )

    payload = {
        "model": spec.key,
        "model_label": spec.label,
        "search_type": spec.search_type,
        "grid": _to_json_safe(spec.param_grid),
        "n_candidates": n_candidates,
        "cv_folds": CV_FOLDS,
        "scoring": {
            "macro_f1": SCORING,
            "high_recall": "recall(label='High')",
            "refit": REFIT_METRIC,
        },
        "subsample_size": spec.subsample_size,
        "search_rows": len(X_search),
        "train_rows": len(X_train),
        "best_params": best_params,
        "best_cv_macro_f1_mean": best_record["macro_f1_mean"],
        "best_cv_macro_f1_std": best_record["macro_f1_std"],
        "best_cv_high_recall_mean": best_record["high_recall_mean"],
        "best_cv_high_recall_std": best_record["high_recall_std"],
        "candidates": candidate_records,
        "search_seconds": round(search_seconds, 3),
        "refit_seconds": round(refit_seconds, 3),
        "fit_seconds": round(total_seconds, 3),
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "date": timestamp,
    }
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"\n=== Final Summary: {spec.label} ({spec.key}) ===")
    print(f"Best params: {best_params}")
    print(
        f"Best CV macro_f1: {best_record['macro_f1_mean']:.4f} +/- "
        f"{best_record['macro_f1_std']:.4f} | "
        f"Best CV high_recall: {best_record['high_recall_mean']:.4f} +/- "
        f"{best_record['high_recall_std']:.4f}"
    )
    print(
        f"Timing: search={search_seconds:.2f}s | refit={refit_seconds:.2f}s | "
        f"total={total_seconds:.2f}s"
    )
    print(f"Saved model   -> {model_path}")
    print(f"Saved results -> {results_path}")

    for warning in _warn_grid_edges(spec.param_grid, best_params):
        print(warning)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ``src.train``."""
    parser = argparse.ArgumentParser(description="Stage 4 model tuning script.")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--smoke",
        action="store_true",
        help="Run 5,000-row, 2-fold, 2-candidate smoke check across all 3 models.",
    )
    mode_group.add_argument(
        "--model",
        choices=("lr", "rf", "svm"),
        help="Run full CV search for the chosen model and refit on full TRAIN.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point for smoke test or single-model tuning."""
    args = parse_args(argv)
    if args.smoke:
        run_smoke()
    else:
        run_model_tuning(args.model)


if __name__ == "__main__":
    main()
