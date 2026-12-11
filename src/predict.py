"""Inference: load the saved pipeline once, turn form answers into a prediction.

The form specification is derived from the model's own curated codes, so the
form and the model can never disagree.

Top-3 explanation:
  * Logistic Regression: coefficient x scaled value (answered questions only).
  * Tree models (Random Forest): occlusion. Each answered question is removed
    in turn and we measure how much the probability of the predicted class
    drops. Ties (when several answers are redundant) are broken by the
    forest's global feature importance.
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
# Choose the model without editing code:  set TRIAGE_MODEL=models\final_model.joblib
MODEL_PATH = Path(os.environ.get("TRIAGE_MODEL", ROOT / "models" / "final_model.joblib"))
if not MODEL_PATH.exists():                      # fall back to the Stage 3 baseline
    MODEL_PATH = ROOT / "models" / "baseline_lr.joblib"


class Predictor:
    """Holds the fitted pipeline, the form spec and the evidence metadata."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}. "
                "Train one first (python -m src.train_baseline) or freeze the final model "
                "(python -m src.finalize --source tuned_rf).")
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.model_meta: dict[str, Any] = bundle["meta"]
        self.evidences = load_evidences()
        codes = self.pipeline.named_steps["features"].curated_codes
        self.spec = build_form_spec(self.evidences, tuple(codes))
        self._by_code = {f["code"]: f for f in self.spec}

        clf = self.pipeline[-1]
        self._importance: dict[str, float] = {}
        if hasattr(clf, "feature_importances_"):
            cols = self.pipeline.named_steps["encode"].get_feature_names_out()
            self._importance = dict(zip(cols, clf.feature_importances_))
        self.predict(age=5, sex="F", answers={})     # warm-up: first call is slower

    # ------------------------------------------------------------------ labels
    def feature_label(self, name: str) -> str:
        """Human-readable text for a model feature name (used by the LR explanation)."""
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

    def _token_label(self, token: str) -> str:
        """Human-readable text for one answered evidence token."""
        code, _, val = token.partition("_@_")
        field = self._by_code.get(code)
        question = field["question"] if field else code
        if not val:
            return question
        if field and field["kind"] in ("single_choice", "multi_choice"):
            label = next((o["label"] for o in field["options"] if o["value"] == val), val)
            return f"{question} {label}"
        return f"{question} (level {val})"

    @staticmethod
    def _token_feature(token: str) -> str:
        """Model feature name that a token feeds (for the importance tie-break)."""
        code, _, val = token.partition("_@_")
        if not val:
            return f"bin__{code}"
        return f"ord__{code}" if val.lstrip("-").isdigit() else f"tok__{token}"

    # --------------------------------------------------------------- explanation
    def _explain(self, row: pd.DataFrame, class_index: int, tokens: list[str],
                 base_proba: float) -> list[dict]:
        clf = self.pipeline[-1]
        if hasattr(clf, "coef_"):
            return self._explain_linear(row, class_index)
        return self._explain_occlusion(row, class_index, tokens, base_proba)

    def _explain_linear(self, row: pd.DataFrame, class_index: int) -> list[dict]:
        clf = self.pipeline[-1]
        raw = self.pipeline.named_steps["features"].transform(row).iloc[0]   # before scaling
        x = self.pipeline.named_steps["encode"].transform(raw.to_frame().T).iloc[0]
        contrib = pd.Series(clf.coef_[class_index] * x.to_numpy(), index=x.index)
        # Only answered questions can be a reason (scaling turns an unanswered 0 negative).
        keep = [c for c in contrib.index
                if c.startswith(("bin__", "tok__", "ord__")) and raw[c] > 0]
        top = contrib[keep][contrib[keep] > 0].sort_values(ascending=False).head(3)
        return [{"feature": self.feature_label(n), "contribution": round(float(v), 3)}
                for n, v in top.items()]

    def _explain_occlusion(self, row: pd.DataFrame, class_index: int, tokens: list[str],
                           base_proba: float) -> list[dict]:
        if not tokens:
            return []
        variants = pd.concat([row] * len(tokens), ignore_index=True)
        variants["EVIDENCES"] = [str([t for t in tokens if t != drop]) for drop in tokens]
        proba = self.pipeline.predict_proba(variants)[:, class_index]   # one batched call
        drops = base_proba - proba                                      # probability points
        ranked = sorted(
            zip(tokens, drops),
            key=lambda td: (td[1], self._importance.get(self._token_feature(td[0]), 0.0)),
            reverse=True)
        return [{"feature": self._token_label(t), "contribution": round(float(d), 3)}
                for t, d in ranked[:3]]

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
            "top_features": self._explain(row, k, tokens, float(proba[k])),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "model_version": str(self.model_meta.get("name", "unknown")),
        }


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Load the model once per process."""
    return Predictor()
