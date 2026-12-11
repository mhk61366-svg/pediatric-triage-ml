"""Hyperparameter search grids and CV configuration for Stage 4 model tuning.
Configuration only — Hamad edits the grids, subsampling caps, and search
budget here without modifying ``src/train.py``.
"""
from __future__ import annotations
from typing import Any

CV_FOLDS: int = 5
SCORING: str = "f1_macro"
# Maximum training rows used during CV search per model (None = full train).
# When subsampled for search, the winning candidate is refit on full train.
SEARCH_SUBSAMPLE: dict[str, int | None] = {
    "lr": None,
    "rf": None,
    "svm": None,
}

# Logistic Regression: full grid search (5 x 2 = 10 candidates)
LR_MAX_ITER: int = 2000
LR_PARAM_GRID: dict[str, list[Any]] = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
}

# Random Forest: randomized search (3 x 3 x 3 x 2 = 54 space, N_ITER = 12)
N_ITER: int = 12
RF_PARAM_GRID: dict[str, list[Any]] = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [12, 20, None],
    "model__min_samples_leaf": [1, 2, 5],
    "model__class_weight": ["balanced_subsample", None],
}

# SVM: LinearSVC inside CalibratedClassifierCV(method="sigmoid", cv=3); full grid (4 candidates)
SVM_CALIBRATION_METHOD: str = "sigmoid"
SVM_CALIBRATION_CV: int = 3
SVM_CLASS_WEIGHT: str | None = "balanced"
SVM_MAX_ITER: int = 5000
SVM_PARAM_GRID: dict[str, list[Any]] = {
    "model__estimator__C": [0.001, 0.01, 0.1, 1, 10],
}
