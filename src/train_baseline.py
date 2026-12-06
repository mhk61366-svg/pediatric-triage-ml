"""Train the Stage 3 baseline (Logistic Regression, Strategy B) and save it.

Run from the project root:   python -m src.train_baseline

Uses the TRAIN split for fitting and the VALIDATION split for a sanity check.
The test split is never loaded here.
"""
from __future__ import annotations

import datetime
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import HIGH_RISK_CONDITIONS, MAX_AGE, RISK_TIER_MAP
from src.data import (filter_pediatric, load_evidences,
                      load_train_patients, load_validate_patients)
from src.features import FINAL_CURATED_FEATURE_CODES, RESPIRATORY_KEYWORDS
from src.pipeline import build_pipeline, respiratory_codes_from

try:
    from src.config import SEED
except ImportError:                      # config may name it RANDOM_SEED
    from src.config import RANDOM_SEED as SEED

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "baseline_lr.joblib"
LABELS = ["High", "Moderate", "Low"]


def tier_target(df: pd.DataFrame) -> pd.Series:
    """Risk tier from PATHOLOGY via the mapping in config.py."""
    y = df["PATHOLOGY"].map(RISK_TIER_MAP)
    if y.isna().any():
        missing = sorted(df.loc[y.isna(), "PATHOLOGY"].unique())
        raise ValueError(f"RISK_TIER_MAP is missing conditions: {missing}")
    return y


def main() -> None:
    assert all(RISK_TIER_MAP[c] == "High" for c in HIGH_RISK_CONDITIONS), \
        "every High-Risk condition must map to 'High'"

    evidences = load_evidences()
    codes = tuple(FINAL_CURATED_FEATURE_CODES)
    meta = {c: {"data_type": evidences[c].get("data_type", "B"),
                "question_en": evidences[c].get("question_en", "")} for c in codes}
    resp = respiratory_codes_from(meta, RESPIRATORY_KEYWORDS)
    print(f"curated codes: {len(codes)} | respiratory codes: {len(resp)}")

    train = filter_pediatric(load_train_patients(), max_age=MAX_AGE)
    val = filter_pediatric(load_validate_patients(), max_age=MAX_AGE)
    X_tr, y_tr = train[["AGE", "SEX", "EVIDENCES"]], tier_target(train)
    X_va, y_va = val[["AGE", "SEX", "EVIDENCES"]], tier_target(val)

    pipe = build_pipeline(codes, meta, resp, seed=SEED)
    t0 = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    print(f"trained in {time.perf_counter() - t0:.1f}s | "
          f"{len(pipe.named_steps['features'].feature_names_)} features")

    pred = pipe.predict(X_va)
    acc = accuracy_score(y_va, pred)
    rec_high = ((pred == "High") & (y_va == "High")).sum() / (y_va == "High").sum()
    print(f"\nvalidation accuracy: {acc:.4f} | High recall: {rec_high:.4f}")
    print(classification_report(y_va, pred, labels=LABELS, digits=4))
    print(pd.DataFrame(confusion_matrix(y_va, pred, labels=LABELS),
                       index=LABELS, columns=LABELS))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "pipeline": pipe,
        "meta": {
            "name": "baseline_lr",
            "trained": datetime.datetime.now().isoformat(timespec="seconds"),
            "sklearn": sklearn.__version__,
            "seed": SEED,
            "classes": list(pipe.classes_),
            "val_accuracy": round(float(acc), 4),
            "val_high_recall": round(float(rec_high), 4),
        },
    }, MODEL_PATH)
    print(f"\nsaved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
