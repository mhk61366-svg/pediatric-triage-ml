"""Validation and guarded final-test evaluation script for Stage 4 models.
Evaluates the tuned pipelines (``tuned_lr``, ``tuned_rf``, ``tuned_svm``) on
the official pediatric VALIDATION split and writes ``results/validation_metrics.json``.
The test split path is intentionally guarded behind ``--model`` and
``--confirm-final`` and is NOT implemented yet so the test split cannot be
loaded or evaluated prematurely.
Run from the project root:
    python -m src.evaluate --split validation
    python -m src.evaluate --split test
"""
from __future__ import annotations
import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import (
    HIGH_RISK_CONDITIONS,
    MAX_AGE,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.data import filter_pediatric, load_validate_patients
from src.pipeline import age_band
from src.train import FEATURE_COLUMNS, derive_risk_target

MODEL_KEYS: tuple[str, ...] = ("lr", "rf", "svm")
LABELS: tuple[str, str, str] = ("High", "Moderate", "Low")
WARMUP_CALLS: int = 20
LATENCY_CALLS: int = 200
HIGH_RISK_RECALL_TARGET: float = 0.92
ACCURACY_TARGET: float = 0.85
LATENCY_LIMIT_MS: float = 2000.0
LATENCY_WARN_RATIO: float = 0.80  # Warn if within 20% of the 2 s limit (AGENTS.md)
OUTPUT_FILENAME: str = "validation_metrics.json"


def load_validation_data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load and filter the VALIDATION split only, returning X, y, and pathologies."""
    raw_val = load_validate_patients()
    ped_val = filter_pediatric(raw_val, max_age=MAX_AGE)

    X_val = ped_val[list(FEATURE_COLUMNS)].copy()
    y_val = derive_risk_target(ped_val)
    pathologies = ped_val["PATHOLOGY"].copy()

    assert not X_val.isna().any().any(), "Unexpected NaN values in X_val."
    assert not y_val.isna().any(), "Unexpected NaN values in y_val."

    _print_validation_evidence(raw_val.shape, ped_val, X_val, y_val)
    return X_val, y_val, pathologies


def _print_validation_evidence(
    raw_shape: tuple[int, int],
    ped_df: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> None:
    """Print AGENTS.md data-step evidence for the loaded VALIDATION split."""
    n_rows = len(ped_df)
    print("=== VALIDATION Split Loaded (Pediatric Filter) ===")
    print(f"Shape before filter: {raw_shape} | Shape after filter: {ped_df.shape}")
    print(f"Feature matrix shape: {X_val.shape} | Target length: {len(y_val)}")

    tier_counts = y_val.value_counts()
    print("Risk tier counts:")
    for tier in LABELS:
        cnt = int(tier_counts.get(tier, 0))
        print(f"  {tier}: {cnt} ({cnt / n_rows * 100.0:.2f}%)")

    path_counts = ped_df["PATHOLOGY"].value_counts()
    print("High-Risk condition case counts:")
    for cond in HIGH_RISK_CONDITIONS:
        cnt = int(path_counts.get(cond, 0))
        print(f"  {cond}: {cnt} ({cnt / n_rows * 100.0:.2f}%)")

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
    print(f"Null counts: X={int(X_val.isna().sum().sum())}, y={int(y_val.isna().sum())}")
    print("Sample rows (first 2):")
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(ped_df[["AGE", "SEX", "PATHOLOGY"]].head(2))


def load_tuned_model(model_key: str) -> tuple[Any, dict[str, Any], Path]:
    """Load a saved tuned pipeline bundle from ``models/tuned_<key>.joblib``."""
    model_path = MODELS_DIR / f"tuned_{model_key}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Tuned model not found: {model_path}. Run python -m src.train --model {model_key} first."
        )
    bundle = joblib.load(model_path)
    return bundle["pipeline"], dict(bundle.get("meta", {})), model_path


def compute_per_condition_recall(
    pathologies: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute High-tier recall and validation case count for each HIGH_RISK_CONDITION."""
    results: dict[str, dict[str, Any]] = {}
    path_arr = pathologies.to_numpy()
    for cond in HIGH_RISK_CONDITIONS:
        mask = path_arr == cond
        cases = int(np.sum(mask))
        detected = int(np.sum(y_pred[mask] == "High")) if cases > 0 else 0
        recall = float(detected / cases) if cases > 0 else 0.0
        results[cond] = {
            "cases": cases,
            "detected": detected,
            "recall": recall,
        }
    return results


def measure_single_prediction_latency(
    pipeline: Any,
    X_val: pd.DataFrame,
    seed: int = RANDOM_SEED,
    warmup_calls: int = WARMUP_CALLS,
    n_calls: int = LATENCY_CALLS,
) -> dict[str, Any]:
    """Time ``pipeline.predict_proba`` on single-row frames after warm-ups."""
    total_needed = warmup_calls + n_calls
    rng = np.random.default_rng(seed)
    replace = total_needed > len(X_val)
    indices = rng.choice(len(X_val), size=total_needed, replace=replace)

    # Pre-slice one-row frames so DataFrame indexing is excluded from model latency.
    warmup_rows = [X_val.iloc[[int(idx)]] for idx in indices[:warmup_calls]]
    timed_rows = [X_val.iloc[[int(idx)]] for idx in indices[warmup_calls:]]

    for row in warmup_rows:
        pipeline.predict_proba(row)

    latencies_ms: list[float] = []
    for row in timed_rows:
        t0 = time.perf_counter()
        pipeline.predict_proba(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "warmup_calls": warmup_calls,
        "n_calls": n_calls,
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def evaluate_model(
    model_key: str,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    pathologies: pd.Series,
) -> dict[str, Any]:
    """Evaluate one tuned model on the validation split and return structured metrics."""
    pipeline, meta, model_path = load_tuned_model(model_key)

    t0 = time.perf_counter()
    y_pred = np.asarray(pipeline.predict(X_val))
    batch_predict_seconds = time.perf_counter() - t0

    acc = float(accuracy_score(y_val, y_pred))
    macro_f1 = float(
        f1_score(y_val, y_pred, labels=list(LABELS), average="macro", zero_division=0)
    )
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_val, y_pred, labels=list(LABELS), zero_division=0
    )
    per_class = {
        label: {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }
        for idx, label in enumerate(LABELS)
    }

    cm = confusion_matrix(y_val, y_pred, labels=list(LABELS))
    per_condition = compute_per_condition_recall(pathologies, y_pred)
    latency = measure_single_prediction_latency(pipeline, X_val, seed=RANDOM_SEED)

    high_recall = per_class["High"]["recall"]
    high_precision = per_class["High"]["precision"]

    record = {
        "model": model_key,
        "model_name": meta.get("name", f"tuned_{model_key}"),
        "model_path": str(model_path.relative_to(MODELS_DIR.parent)),
        "best_params": meta.get("best_params"),
        "train_cv": {
            "cv_macro_f1_mean": meta.get("cv_macro_f1_mean"),
            "cv_macro_f1_std": meta.get("cv_macro_f1_std"),
            "cv_high_recall_mean": meta.get("cv_high_recall_mean"),
            "cv_high_recall_std": meta.get("cv_high_recall_std"),
            "train_rows": meta.get("train_rows"),
            "fit_seconds": meta.get("fit_seconds"),
        },
        "validation": {
            "n_rows": len(X_val),
            "accuracy": acc,
            "macro_f1": macro_f1,
            "high_risk_recall": high_recall,
            "high_risk_precision": high_precision,
            "per_class": per_class,
            "confusion_matrix": {
                "labels": list(LABELS),
                "matrix": cm.tolist(),
            },
            "per_condition_recall": per_condition,
            "batch_predict_seconds": round(batch_predict_seconds, 4),
        },
        "latency": latency,
        "constraints": {
            "high_risk_recall_ge_0_92": high_recall >= HIGH_RISK_RECALL_TARGET,
            "accuracy_ge_0_85": acc >= ACCURACY_TARGET,
            "latency_mean_le_2000ms": latency["mean_ms"] <= LATENCY_LIMIT_MS,
        },
    }

    _print_model_report(record)
    return record


def _print_model_report(record: dict[str, Any]) -> None:
    """Print side-by-side train CV vs validation metrics for one evaluated model."""
    cv = record["train_cv"]
    val = record["validation"]
    lat = record["latency"]

    print(f"\n=== Evaluation: {record['model_name']} ({record['model']}) ===")
    print(f"Best params: {record['best_params']}")
    print(
        f"Train CV (5-fold): macro_f1={cv['cv_macro_f1_mean']} +/- {cv['cv_macro_f1_std']} | "
        f"high_recall={cv['cv_high_recall_mean']} +/- {cv['cv_high_recall_std']}"
    )
    print(
        f"Validation       : accuracy={val['accuracy']:.4f} | "
        f"macro_f1={val['macro_f1']:.4f} | "
        f"High-Risk recall={val['high_risk_recall']:.4f} | "
        f"High-Risk precision={val['high_risk_precision']:.4f} | "
        f"batch_time={val['batch_predict_seconds']:.2f}s"
    )

    print("Per-class validation metrics:")
    for label in LABELS:
        m = val["per_class"][label]
        print(
            f"  {label:<8} | P={m['precision']:.4f} | R={m['recall']:.4f} | "
            f"F1={m['f1']:.4f} | support={m['support']}"
        )

    cm_df = pd.DataFrame(
        val["confusion_matrix"]["matrix"],
        index=[f"true_{lbl}" for lbl in LABELS],
        columns=[f"pred_{lbl}" for lbl in LABELS],
    )
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm_df)

    print("Per-condition High-Risk recall (validation):")
    for cond in HIGH_RISK_CONDITIONS:
        c = val["per_condition_recall"][cond]
        print(f"  {cond:<15} | cases={c['cases']:>4} | detected={c['detected']:>4} | recall={c['recall']:.4f}")

    print(
        f"Single-prediction latency (predict_proba, {lat['warmup_calls']} warm-ups, "
        f"{lat['n_calls']} calls): mean={lat['mean_ms']:.3f} ms | "
        f"p95={lat['p95_ms']:.3f} ms | min={lat['min_ms']:.3f} ms | max={lat['max_ms']:.3f} ms"
    )
    if lat["mean_ms"] >= LATENCY_LIMIT_MS * LATENCY_WARN_RATIO:
        print(
            f"[WARNING] Latency mean ({lat['mean_ms']:.1f} ms) is within 20% of "
            f"the {LATENCY_LIMIT_MS:.0f} ms limit."
        )


def run_validation(model_keys: tuple[str, ...] = MODEL_KEYS) -> Path:
    """Evaluate all tuned models on the VALIDATION split and save JSON results."""
    X_val, y_val, pathologies = load_validation_data()

    results_by_model: dict[str, Any] = {}
    for key in model_keys:
        results_by_model[key] = evaluate_model(key, X_val, y_val, pathologies)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / OUTPUT_FILENAME
    payload = {
        "split": "validation",
        "n_rows": len(X_val),
        "labels": list(LABELS),
        "high_risk_conditions": list(HIGH_RISK_CONDITIONS),
        "seed": RANDOM_SEED,
        "sklearn_version": sklearn.__version__,
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "models": results_by_model,
    }
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"\nSaved validation evaluation metrics -> {out_path}")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for validation or guarded final test evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate tuned pediatric triage models.")
    parser.add_argument(
        "--split",
        required=True,
        choices=("validation", "test"),
        help="Dataset split to evaluate on ('validation' or guarded 'test').",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_KEYS,
        default=None,
        help="Single model key to evaluate (required together with --confirm-final for test).",
    )
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="Explicit confirmation flag required before final test-split evaluation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point enforcing the test-split safety guard."""
    args = parse_args(argv)
    if args.split == "test":
        if not (args.model and args.confirm_final):
            print(
                "Error: --split test is locked to protect the single-use test split. "
                "Both --model {lr,rf,svm} and --confirm-final must be provided.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(
            "Error: Final test-split evaluation is not implemented yet. "
            "Complete validation review and Gate 4 approval before unlocking the test path.",
            file=sys.stderr,
        )
        sys.exit(1)

    keys = (args.model,) if args.model else MODEL_KEYS
    run_validation(keys)


if __name__ == "__main__":
    main()
