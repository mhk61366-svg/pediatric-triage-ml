"""Production feature pipeline (Strategy B).

Input  : a raw patient frame with columns AGE, SEX, EVIDENCES.
Output : numeric feature matrix, scaled on numeric columns only.

The same fitted Pipeline object is used for training and for the API, so the
two can never disagree about how features are built.

Strategy B as decided in DESIGN.md:
  * binary evidences        -> 0/1 column            (bin__E_xxx)
  * integer-valued answers  -> one ordinal column    (ord__E_xxx)
  * other categorical values-> one-hot per token     (tok__E_xxx_@_V_yy)
  * StandardScaler on numeric columns only (age, ordinal, derived counts)
Derived features are computed from the curated form codes only:
  evidence_count, respiratory_count, age band.
"""
from __future__ import annotations

import ast
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_NUMERIC = ("AGE", "evidence_count", "respiratory_count")
AGE_BANDS = ("0-4", "5-8", "9-12")


def parse_tokens(value: Any) -> list[str]:
    """Parse a raw EVIDENCES cell (list or its string form) into tokens."""
    if isinstance(value, list):
        return [str(t) for t in value]
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [str(t) for t in parsed]
    return []


def age_band(age: float) -> str:
    """Map an age in years to its band."""
    if age <= 4:
        return "0-4"
    if age <= 8:
        return "5-8"
    return "9-12"


def respiratory_codes_from(meta: dict[str, dict], keywords: Iterable[str]) -> tuple[str, ...]:
    """Curated codes whose question text mentions a respiratory keyword."""
    kws = tuple(keywords)
    return tuple(
        code for code, m in meta.items()
        if any(k in str(m.get("question_en", "")).lower() for k in kws)
    )


class FormFeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw patient frame -> feature DataFrame, restricted to curated codes."""

    def __init__(self, curated_codes, meta, respiratory_codes):
        self.curated_codes = curated_codes
        self.meta = meta                  # {code: {"data_type":..., "question_en":...}}
        self.respiratory_codes = respiratory_codes

    def fit(self, X, y=None):
        curated = set(self.curated_codes)
        ordinal: set[str] = set()
        onehot: set[str] = set()
        for toks in X["EVIDENCES"].map(parse_tokens):
            for t in toks:
                if "_@_" not in t:
                    continue
                code, val = t.split("_@_", 1)
                if code not in curated:
                    continue
                if val.lstrip("-").isdigit():
                    ordinal.add(code)
                else:
                    onehot.add(t)          # vocabulary learned from train only
        binary = [c for c in self.curated_codes
                  if self.meta[c].get("data_type", "B") == "B"]
        names = ["AGE", "SEX_M"] + [f"ageband__{b}" for b in AGE_BANDS]
        names += ["evidence_count", "respiratory_count"]
        names += [f"bin__{c}" for c in binary]
        names += [f"ord__{c}" for c in sorted(ordinal)]
        names += [f"tok__{t}" for t in sorted(onehot)]
        self.feature_names_ = names
        return self

    def transform(self, X):
        curated = set(self.curated_codes)
        resp = set(self.respiratory_codes)
        idx = {name: i for i, name in enumerate(self.feature_names_)}
        out = np.zeros((len(X), len(self.feature_names_)), dtype=np.float32)

        ages = X["AGE"].to_numpy()
        males = (X["SEX"].to_numpy() == "M")
        for r, toks in enumerate(X["EVIDENCES"].map(parse_tokens)):
            present: set[str] = set()
            for t in toks:
                if "_@_" in t:
                    code, val = t.split("_@_", 1)
                    if code not in curated:
                        continue
                    present.add(code)
                    if val.lstrip("-").isdigit():
                        j = idx.get(f"ord__{code}")
                        if j is not None:
                            out[r, j] = float(val)
                    else:
                        j = idx.get(f"tok__{t}")   # unseen values are ignored
                        if j is not None:
                            out[r, j] = 1.0
                elif t in curated:
                    present.add(t)
                    j = idx.get(f"bin__{t}")
                    if j is not None:
                        out[r, j] = 1.0
            out[r, idx["evidence_count"]] = len(present)
            out[r, idx["respiratory_count"]] = len(present & resp)
            out[r, idx["AGE"]] = ages[r]
            out[r, idx["SEX_M"]] = float(males[r])
            out[r, idx[f"ageband__{age_band(ages[r])}"]] = 1.0
        return pd.DataFrame(out, columns=self.feature_names_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Columns that get scaled (a named function so the model can be pickled)."""
    return [c for c in df.columns if c in BASE_NUMERIC or c.startswith("ord__")]


def build_pipeline(curated_codes, meta, respiratory_codes, classifier=None, seed: int = 42) -> Pipeline:
    """FormFeatureBuilder -> scale numeric columns -> classifier."""
    encode = ColumnTransformer(
        [("scale", StandardScaler(), numeric_columns)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    encode.set_output(transform="pandas")
    if classifier is None:
        classifier = LogisticRegression(max_iter=2000, class_weight="balanced",
                                        random_state=seed)
    return Pipeline([
        ("features", FormFeatureBuilder(tuple(curated_codes), meta, tuple(respiratory_codes))),
        ("encode", encode),
        ("model", classifier),
    ])
