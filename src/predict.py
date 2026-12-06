"""Inference: load the saved pipeline once, turn form answers into a prediction.

The form specification is derived from the model's own curated codes, so the
form and the model can never disagree.

Explanation (Stage 3 baseline): for Logistic Regression the contribution of a
feature to the predicted class is coefficient x scaled value. The final
explanation method is a Gate 5 decision; the response format stays the same.
"""
from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data import load_evidences
from src.form_spec import answers_to_tokens, build_form_spec, value_label

ROOT = Path(__file__).resolve().parent.parent
# Switch models without editing code:  set TRIAGE_MODEL=models\final_model.joblib
MODEL_PATH = Path(os.environ.get("TRIAGE_MODEL", ROOT / "models" / "baseline_lr.joblib"))


class Predictor:
    """Holds the fitted pipeline, the form spec and the evidence metadata."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. "
                "Train one first:  python -m src.train_baseline")
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.model_meta: dict[str, Any] = bundle["meta"]
        self.evidences = load_evidences()
        codes = self.pipeline.named_steps["features"].curated_codes
        self.spec = build_form_spec(self.evidences, tuple(codes))
        self.predict(age=5, sex="F", answers={})     # warm-up: first call is slower

    # ------------------------------------------------------------------ labels
    def feature_label(self, name: str) -> str:
        """Human-readable text for a model feature name."""
        if name.startswith("bin__"):
            return self.evidences[name[5:]].get("question_en", name)
        if name.startswith("ord__"):
            return self.evidences[name[5:]].get("question_en", name) + " (level)"
        if name.startswith("tok__"):
            code, val = name[5:].split("_@_", 1)
            meaning = self.evidences[code].get("value_meaning") or {}
            question = self.evidences[code].get("question_en", code)
            return f"{question} {value_label(meaning.get(val), val)}"
        return name

    # --------------------------------------------------------------- explanation
    def _explain(self, row: pd.DataFrame, class_index: int) -> list[dict]:
        clf = self.pipeline[-1]
        if not hasattr(clf, "coef_"):
            return []
        raw = self.pipeline.named_steps["features"].transform(row).iloc[0]   # before scaling
        x = self.pipeline.named_steps["encode"].transform(raw.to_frame().T).iloc[0]
        contrib = pd.Series(clf.coef_[class_index] * x.to_numpy(), index=x.index)
        # Only questions the nurse actually answered can be a reason. (Scaling turns an
        # unanswered 0 into a negative number, which must not look like a contribution.)
        keep = [c for c in contrib.index
                if c.startswith(("bin__", "tok__", "ord__")) and raw[c] > 0]
        top = contrib[keep][contrib[keep] > 0].sort_values(ascending=False).head(3)
        return [{"feature": self.feature_label(n), "contribution": round(float(v), 3)}
                for n, v in top.items()]

    # ---------------------------------------------------------------- prediction
    def predict(self, age: int, sex: str, answers: dict[str, Any]) -> dict[str, Any]:
        """Predict the risk category for one patient."""
        t0 = time.perf_counter()
        tokens = answers_to_tokens(answers, self.spec)
        row = pd.DataFrame([{"AGE": age, "SEX": sex, "EVIDENCES": str(tokens)}])
        proba = self.pipeline.predict_proba(row)[0]
        classes = list(self.pipeline.classes_)
        k = int(np.argmax(proba))
        return {
            "risk_category": classes[k],
            "confidence": round(float(proba[k]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
            "top_features": self._explain(row, k),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "model_version": str(self.model_meta.get("name", "unknown")),
        }


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Load the model once per process."""
    return Predictor()
