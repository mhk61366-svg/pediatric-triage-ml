"""Feature construction and leakage-safe preprocessing for pediatric triage."""

from ast import literal_eval
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import HIGH_RISK_CONDITIONS


FINAL_CURATED_FEATURE_CODES: tuple[str, ...] = (
    "E_112",
    "E_12",
    "E_129",
    "E_130",
    "E_134",
    "E_151",
    "E_166",
    "E_181",
    "E_183",
    "E_190",
    "E_194",
    "E_203",
    "E_209",
    "E_212",
    "E_214",
    "E_219",
    "E_32",
    "E_33",
    "E_4",
    "E_40",
    "E_54",
    "E_65",
    "E_66",
    "E_91",
)

AGE_BANDS: tuple[str, ...] = ("0-4", "5-8", "9-12")
RESPIRATORY_KEYWORDS: tuple[str, ...] = (
    "respir",
    "breath",
    "breathe",
    "breathing",
    "cough",
    "wheez",
)


def parse_evidence_tokens(value: Any) -> list[str]:
    """Parse a raw EVIDENCES cell or token sequence into full tokens."""
    if isinstance(value, str):
        parsed = literal_eval(value)
        if not isinstance(parsed, (list, tuple)):
            raise ValueError("EVIDENCES must contain a list of tokens")
        return [str(token) for token in parsed]
    if isinstance(value, (list, tuple)):
        return [str(token) for token in value]
    raise TypeError(f"Unsupported EVIDENCES value type: {type(value).__name__}")


def _base_code(token: str) -> str:
    """Return an evidence code, whether or not its token has a value suffix."""
    return token.split("_@_", 1)[0].strip()


def _integer_suffix(token: str) -> int | None:
    """Return an integer token value, or None when the token is not ordinal."""
    _, separator, suffix = token.partition("_@_")
    if not separator:
        return None
    try:
        return int(suffix)
    except ValueError:
        return None


def evidence_base_codes(value: Any) -> set[str]:
    """Return unique evidence codes, including binary tokens without values."""
    return {
        code
        for token in parse_evidence_tokens(value)
        if (code := _base_code(token))
    }


def derive_age_band(age: float) -> str:
    """Map pediatric age to the approved 0-4, 5-8, and 9-12 bands."""
    if age <= 4:
        return AGE_BANDS[0]
    if age <= 8:
        return AGE_BANDS[1]
    return AGE_BANDS[2]


def respiratory_feature_codes(evidences: Mapping[str, Any]) -> set[str]:
    """Return curated evidence codes whose English questions are respiratory."""
    return {
        code
        for code in FINAL_CURATED_FEATURE_CODES
        if any(
            keyword in evidences.get(code, {}).get("question_en", "").lower()
            for keyword in RESPIRATORY_KEYWORDS
        )
    }


def build_feature_frame(
    df: pd.DataFrame,
    evidences: Mapping[str, Any],
) -> pd.DataFrame:
    """Build raw curated tokens and derived fields for the preprocessing pipeline."""
    curated_codes = set(FINAL_CURATED_FEATURE_CODES)
    initial_values = (
        df["INITIAL_EVIDENCE"]
        if "INITIAL_EVIDENCE" in df.columns
        else pd.Series(None, index=df.index, dtype=object)
    )
    token_rows: list[tuple[str, ...]] = []
    for raw_tokens, initial in zip(df["EVIDENCES"], initial_values):
        tokens = parse_evidence_tokens(raw_tokens)
        if pd.notna(initial):
            tokens = [token for token in tokens if token != str(initial)]
        token_rows.append(
            tuple(token for token in tokens if _base_code(token) in curated_codes)
        )

    curated_token_series = pd.Series(token_rows, index=df.index, dtype=object)
    code_sets = curated_token_series.apply(evidence_base_codes)
    respiratory_codes = respiratory_feature_codes(evidences)

    frame = pd.DataFrame(index=df.index)
    frame["AGE"] = pd.to_numeric(df["AGE"], errors="raise")
    frame["SEX"] = df["SEX"].astype(str)
    frame["age_band"] = frame["AGE"].apply(derive_age_band)
    frame["evidence_tokens"] = curated_token_series
    frame["evidence_count"] = code_sets.apply(len).astype("int16")
    frame["respiratory_symptom_count"] = code_sets.apply(
        lambda codes: len(codes & respiratory_codes)
    ).astype("int16")
    return frame


def build_target(df: pd.DataFrame) -> pd.Series:
    """Create the collapsed development target High versus Other."""
    return df["PATHOLOGY"].isin(HIGH_RISK_CONDITIONS).astype("int8")


def _token_rows_and_index(values: Any) -> tuple[list[list[str]], pd.Index | None]:
    """Normalize a one-column transformer input into token rows."""
    if isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError("Evidence-token transformer expects one input column")
        index = values.index
        raw_rows = values.iloc[:, 0].tolist()
    elif isinstance(values, pd.Series):
        index = values.index
        raw_rows = values.tolist()
    else:
        array = np.asarray(values, dtype=object)
        if array.ndim == 2:
            if array.shape[1] != 1:
                raise ValueError("Evidence-token transformer expects one input column")
            array = array[:, 0]
        if array.ndim != 1:
            raise ValueError("Evidence-token input must be one-dimensional")
        index = None
        raw_rows = array.tolist()
    return [parse_evidence_tokens(row) for row in raw_rows], index


class CuratedEvidenceTokenEncoder(BaseEstimator, TransformerMixin):
    """Encode curated B evidence and C/M tokens using a train-fit vocabulary."""

    def __init__(
        self,
        evidence_metadata: Mapping[str, Any],
        strategy: str,
    ) -> None:
        self.evidence_metadata = evidence_metadata
        self.strategy = strategy

    def fit(self, X: Any, y: Any = None) -> "CuratedEvidenceTokenEncoder":
        """Learn C/M token vocabulary and ordinal code schema from training rows."""
        if self.strategy not in {"A", "B"}:
            raise ValueError("strategy must be 'A' or 'B'")
        missing = [
            code for code in FINAL_CURATED_FEATURE_CODES
            if code not in self.evidence_metadata
        ]
        if missing:
            raise KeyError(f"Evidence metadata is missing curated codes: {missing}")

        data_types = {
            code: self.evidence_metadata[code].get("data_type")
            for code in FINAL_CURATED_FEATURE_CODES
        }
        unsupported = {
            code: data_type
            for code, data_type in data_types.items()
            if data_type not in {"B", "C", "M"}
        }
        if unsupported:
            raise ValueError(f"Unsupported curated evidence data types: {unsupported}")

        rows, _ = _token_rows_and_index(X)
        self.binary_codes_ = tuple(
            code for code in FINAL_CURATED_FEATURE_CODES if data_types[code] == "B"
        )
        choice_codes = {
            code for code in FINAL_CURATED_FEATURE_CODES if data_types[code] in {"C", "M"}
        }
        ordinal_codes: set[str] = set()
        token_vocabulary: set[str] = set()
        for row in rows:
            for token in row:
                code = _base_code(token)
                if code not in choice_codes:
                    continue
                if self.strategy == "B" and _integer_suffix(token) is not None:
                    ordinal_codes.add(code)
                else:
                    token_vocabulary.add(token)

        self.ordinal_codes_ = tuple(
            code for code in FINAL_CURATED_FEATURE_CODES if code in ordinal_codes
        )
        self.token_vocabulary_ = tuple(sorted(token_vocabulary))
        self.binary_indices_ = {
            code: index for index, code in enumerate(self.binary_codes_)
        }
        ordinal_offset = len(self.binary_codes_)
        self.ordinal_indices_ = {
            code: ordinal_offset + index
            for index, code in enumerate(self.ordinal_codes_)
        }
        token_offset = ordinal_offset + len(self.ordinal_codes_)
        self.token_indices_ = {
            token: token_offset + index
            for index, token in enumerate(self.token_vocabulary_)
        }
        self.feature_names_out_ = tuple(
            [f"binary__{code}" for code in self.binary_codes_]
            + [f"ordinal__{code}" for code in self.ordinal_codes_]
            + [f"token__{token}" for token in self.token_vocabulary_]
        )
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        """Transform evidence rows; unseen categorical tokens are ignored."""
        check_is_fitted(self, "feature_names_out_")
        rows, index = _token_rows_and_index(X)
        matrix = np.zeros(
            (len(rows), len(self.feature_names_out_)),
            dtype=np.float32,
        )

        for row_index, tokens in enumerate(rows):
            present_codes = evidence_base_codes(tokens)
            for code, column_index in self.binary_indices_.items():
                if code in present_codes:
                    matrix[row_index, column_index] = 1.0

            ordinal_values: dict[str, int] = {}
            for token in tokens:
                code = _base_code(token)
                ordinal_index = self.ordinal_indices_.get(code)
                ordinal_value = _integer_suffix(token)
                if ordinal_index is not None and ordinal_value is not None:
                    previous = ordinal_values.get(code)
                    if previous is not None and previous != ordinal_value:
                        raise ValueError(
                            f"Multiple ordinal values found for evidence code {code}"
                        )
                    ordinal_values[code] = ordinal_value
                    matrix[row_index, ordinal_index] = ordinal_value
                    continue
                token_index = self.token_indices_.get(token)
                if token_index is not None:
                    matrix[row_index, token_index] = 1.0

        return pd.DataFrame(matrix, columns=self.feature_names_out_, index=index)

    def get_feature_names_out(
        self,
        input_features: Any = None,
    ) -> np.ndarray:
        """Return names of the learned binary, ordinal, and token features."""
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)


def _ordinal_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Select integer-token ordinal columns emitted by the evidence encoder."""
    return [column for column in frame.columns if column.startswith("ordinal__")]


def _non_ordinal_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Select binary and one-hot columns emitted by the evidence encoder."""
    return [column for column in frame.columns if not column.startswith("ordinal__")]


def build_preprocessing_pipeline(
    strategy: str,
    evidences: Mapping[str, Any],
) -> Pipeline:
    """Build a training-fit Strategy A or B preprocessing pipeline."""
    if strategy not in {"A", "B"}:
        raise ValueError("strategy must be 'A' or 'B'")

    evidence_transformer: Any = CuratedEvidenceTokenEncoder(evidences, strategy)
    if strategy == "B":
        evidence_transformer = Pipeline(
            [
                ("tokens", evidence_transformer),
                (
                    "scale_ordinal",
                    ColumnTransformer(
                        [
                            ("ordinal", StandardScaler(), _ordinal_feature_columns),
                            ("categorical", "passthrough", _non_ordinal_feature_columns),
                        ],
                        remainder="drop",
                        verbose_feature_names_out=False,
                    ),
                ),
            ]
        )
        age_band_transformer: Any = Pipeline(
            [
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=[list(AGE_BANDS)],
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
        numeric_transformer: Any = StandardScaler()
    else:
        age_band_transformer = OneHotEncoder(handle_unknown="ignore")
        numeric_transformer = "passthrough"

    preprocessor = ColumnTransformer(
        [
            ("evidence", evidence_transformer, "evidence_tokens"),
            (
                "numeric",
                numeric_transformer,
                ["AGE", "evidence_count", "respiratory_symptom_count"],
            ),
            ("sex", OneHotEncoder(handle_unknown="ignore"), ["SEX"]),
            ("age_band", age_band_transformer, ["age_band"]),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor)])


def print_preprocessing_report(
    split_name: str,
    df_before: pd.DataFrame,
    features: pd.DataFrame,
    target: pd.Series,
) -> None:
    """Print numeric and sample evidence for one preprocessing split."""
    total = len(target)
    print(f"=== {split_name} preprocessing evidence ===")
    print(f"Shape before: {df_before.shape}")
    print(f"Shape after feature construction: {features.shape}")
    print("Risk-tier counts:")
    for label, name in ((0, "Other"), (1, "High-Risk")):
        count = int((target == label).sum())
        pct = count / total * 100.0 if total else 0.0
        print(f"  {name}: {count} ({pct:.2f}%)")
    print("High-Risk disease counts:")
    for condition in HIGH_RISK_CONDITIONS:
        count = int((df_before["PATHOLOGY"] == condition).sum())
        pct = count / total * 100.0 if total else 0.0
        print(f"  {condition}: {count} ({pct:.2f}%)")
    print("SEX counts:")
    for sex, count in df_before["SEX"].value_counts(dropna=False).items():
        pct = count / total * 100.0 if total else 0.0
        print(f"  {sex}: {int(count)} ({pct:.2f}%)")
    print("Age-band counts:")
    for band, count in features["age_band"].value_counts().reindex(AGE_BANDS, fill_value=0).items():
        pct = count / total * 100.0 if total else 0.0
        print(f"  {band}: {int(count)} ({pct:.2f}%)")
    print("Null counts:")
    print(features.isna().sum().to_dict())
    print("Sample feature rows:")
    print(features.head(3).to_string(index=False))
