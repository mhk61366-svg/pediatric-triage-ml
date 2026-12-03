"""Raw data loading and inspection utilities for the DDXPlus dataset.

Provides functions to load the three official patient CSV splits and the two
JSON metadata files using paths defined in ``src/config.py``.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CONDITIONS_PATH,
    EVIDENCES_PATH,
    HIGH_RISK_CONDITIONS,
    MAX_AGE,
    RAW_DATA_DIR,
    TEST_PATIENTS_PATH,
    TRAIN_PATIENTS_PATH,
    VALIDATE_PATIENTS_PATH,
)


def list_raw_files(raw_dir: Path = RAW_DATA_DIR) -> list[str]:
    """Return sorted file names present in the raw data directory."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")
    return sorted(entry.name for entry in raw_dir.iterdir() if entry.is_file())


def load_patient_csv(path: Path) -> pd.DataFrame:
    """Load a raw DDXPlus patient CSV file without filtering or transforming.

    DDXPlus patient release files are comma-separated despite lacking a
    ``.csv`` extension.
    """
    if not path.exists():
        raise FileNotFoundError(f"Patient file not found: {path}")
    return pd.read_csv(path)


def load_train_patients() -> pd.DataFrame:
    """Load the official DDXPlus training split without modifications."""
    return load_patient_csv(TRAIN_PATIENTS_PATH)


def load_validate_patients() -> pd.DataFrame:
    """Load the official DDXPlus validation split without modifications."""
    return load_patient_csv(VALIDATE_PATIENTS_PATH)


def load_test_patients() -> pd.DataFrame:
    """Load the official DDXPlus test split without modifications.

    Note: Per AGENTS.md and DESIGN.md, the test split must only be evaluated
    once in ``src/evaluate.py`` after the final model is frozen, or inspected
    here strictly for raw file verification.
    """
    return load_patient_csv(TEST_PATIENTS_PATH)


def load_all_patient_splits() -> dict[str, pd.DataFrame]:
    """Load train, validate, and test patient splits keyed by split name."""
    return {
        "train": load_train_patients(),
        "validate": load_validate_patients(),
        "test": load_test_patients(),
    }


def load_json_file(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file and return its parsed dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_conditions(path: Path = CONDITIONS_PATH) -> dict[str, Any]:
    """Load ``release_conditions.json`` metadata."""
    return load_json_file(path)


def load_evidences(path: Path = EVIDENCES_PATH) -> dict[str, Any]:
    """Load ``release_evidences.json`` metadata."""
    return load_json_file(path)


def check_high_risk_conditions(
    conditions: dict[str, Any],
    high_risk_names: tuple[str, ...] = HIGH_RISK_CONDITIONS,
) -> dict[str, dict[str, Any]]:
    """Check whether each High-Risk condition appears under its English name.

    Inspects both the top-level keys and the ``cond-name-eng`` field in
    ``release_conditions.json`` using case-insensitive matching while recording
    the exact stored English name.
    """
    eng_lookup: dict[str, str] = {}
    for key, meta in conditions.items():
        eng_name = meta.get("cond-name-eng", key)
        eng_lookup[eng_name.lower()] = eng_name

    results: dict[str, dict[str, Any]] = {}
    for name in high_risk_names:
        matched_name = eng_lookup.get(name.lower())
        results[name] = {
            "found": matched_name is not None,
            "exact_eng_name": matched_name,
            "exact_key_match": name in conditions,
        }
    return results


def print_raw_inspection() -> None:
    """Load raw files and print schema, shapes, samples, and metadata checks."""
    raw_files = list_raw_files()
    print("=== Files found in data/raw/ ===")
    for fname in raw_files:
        print(f"  - {fname}")

    conditions = load_conditions()
    evidences = load_evidences()
    print(f"\n=== JSON metadata ===")
    print(f"release_conditions.json: {len(conditions)} conditions")
    print(f"release_evidences.json: {len(evidences)} evidences")

    print("\n=== High-Risk conditions in release_conditions.json ===")
    hr_status = check_high_risk_conditions(conditions)
    for name, info in hr_status.items():
        print(
            f"  - {name}: found={info['found']}, "
            f"cond-name-eng={info['exact_eng_name']!r}, "
            f"exact_key_match={info['exact_key_match']}"
        )

    splits = load_all_patient_splits()
    for split_name, df in splits.items():
        print(f"\n=== Split: {split_name} ===")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print("Dtypes:")
        for col, dtype in df.dtypes.items():
            print(f"  {col}: {dtype}")
        print("Null counts:")
        for col, null_count in df.isna().sum().items():
            print(f"  {col}: {null_count}")
        print(f"AGE range: min={df['AGE'].min()}, max={df['AGE'].max()}")
        print(f"SEX counts: {df['SEX'].value_counts(dropna=False).to_dict()}")
        print(f"Unique PATHOLOGY values: {df['PATHOLOGY'].nunique()}")
        is_high_risk = df["PATHOLOGY"].isin(HIGH_RISK_CONDITIONS)
        hr_count = int(is_high_risk.sum())
        non_hr_count = int((~is_high_risk).sum())
        total = len(df)
        print(
            f"High-Risk vs Other (unfiltered): "
            f"High-Risk={hr_count} ({hr_count / total * 100:.2f}%), "
            f"Other={non_hr_count} ({non_hr_count / total * 100:.2f}%)"
        )
        print("First 3 rows:")
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(df.head(3))


def filter_pediatric(df: pd.DataFrame, max_age: int = MAX_AGE) -> pd.DataFrame:
    """Return a copy of ``df`` containing only pediatric patients (AGE <= max_age)."""
    return df.loc[df["AGE"] <= max_age].copy()


def _format_counts_and_pct(series: pd.Series, total: int) -> list[tuple[Any, int, float]]:
    """Return (value, count, percentage) tuples sorted by descending count."""
    counts = series.value_counts(dropna=False)
    return [(val, int(cnt), (int(cnt) / total * 100.0) if total else 0.0) for val, cnt in counts.items()]


def print_pediatric_split_report(split_name: str, df_raw: pd.DataFrame) -> None:
    """Filter a split to pediatric patients and print full verification statistics."""
    df_ped = filter_pediatric(df_raw, max_age=MAX_AGE)
    n_before = len(df_raw)
    n_after = len(df_ped)
    n_removed = n_before - n_after
    pct_removed = (n_removed / n_before * 100.0) if n_before else 0.0

    print(f"\n=== Pediatric Filter Report: {split_name} (AGE <= {MAX_AGE}) ===")
    print(f"Shape before: {df_raw.shape}")
    print(f"Shape after:  {df_ped.shape}")
    print(f"Rows removed: {n_removed} ({pct_removed:.2f}%)")

    age_series = df_ped["AGE"]
    is_numeric = pd.api.types.is_numeric_dtype(age_series)
    age_nulls = int(age_series.isna().sum())
    fractional_count = int(((age_series % 1) != 0).sum()) if is_numeric else -1
    print(
        f"AGE validation: dtype={age_series.dtype}, is_numeric={is_numeric}, "
        f"nulls={age_nulls}, fractional_values={fractional_count}"
    )
    print("AGE value counts (0 to 12):")
    age_counts = age_series.value_counts().sort_index()
    for age in range(MAX_AGE + 1):
        cnt = int(age_counts.get(age, 0))
        print(f"  AGE {age:2d}: {cnt} ({cnt / n_after * 100.0:.2f}%)")

    print("SEX counts and percentages:")
    for sex, cnt, pct in _format_counts_and_pct(df_ped["SEX"], n_after):
        print(f"  {sex}: {cnt} ({pct:.2f}%)")

    print("Null counts per column:")
    for col, null_cnt in df_ped.isna().sum().items():
        print(f"  {col}: {int(null_cnt)}")

    distinct_before = int(df_raw["PATHOLOGY"].nunique())
    distinct_after = int(df_ped["PATHOLOGY"].nunique())
    print(
        f"Distinct PATHOLOGY count: before={distinct_before}, after={distinct_after} "
        f"(dropped={distinct_before - distinct_after})"
    )
    print("All PATHOLOGY counts and percentages (sorted descending):")
    for pathology, cnt, pct in _format_counts_and_pct(df_ped["PATHOLOGY"], n_after):
        print(f"  {pathology}: {cnt} ({pct:.2f}%)")

    print("High-Risk condition breakdown:")
    pathology_counts = df_ped["PATHOLOGY"].value_counts()
    hr_total = 0
    for cond in HIGH_RISK_CONDITIONS:
        cnt = int(pathology_counts.get(cond, 0))
        hr_total += cnt
        pct = (cnt / n_after * 100.0) if n_after else 0.0
        flag = ""
        if cnt == 0:
            flag = " [FLAG: MISSING]"
        elif pct < 0.5:
            flag = " [FLAG: VERY RARE (<0.5%)]"
        print(f"  {cond}: {cnt} ({pct:.2f}%){flag}")

    other_total = n_after - hr_total
    print(
        f"High-Risk total vs Other: High-Risk={hr_total} ({hr_total / n_after * 100.0:.2f}%), "
        f"Other={other_total} ({other_total / n_after * 100.0:.2f}%)"
    )

    print("Sample rows (first 3):")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(df_ped.head(3))


def print_test_post_filter_counts(df_test_raw: pd.DataFrame) -> None:
    """Print only post-filter row count and High-Risk condition counts for test."""
    df_test_ped = filter_pediatric(df_test_raw, max_age=MAX_AGE)
    print(f"\n=== Test Split Post-Filter Counts ONLY (AGE <= {MAX_AGE}) ===")
    print(f"Post-filter row count: {len(df_test_ped)}")
    pathology_counts = df_test_ped["PATHOLOGY"].value_counts()
    print("High-Risk condition counts (test post-filter):")
    for cond in HIGH_RISK_CONDITIONS:
        print(f"  {cond}: {int(pathology_counts.get(cond, 0))}")


def print_pediatric_filter_report() -> None:
    """Run Stage 1 step 2 pediatric filtering report on train, validate, and test."""
    print_pediatric_split_report("train", load_train_patients())
    print_pediatric_split_report("validate", load_validate_patients())
    # Test split is inspected once only for post-filter row and High-Risk counts.
    print_test_post_filter_counts(load_test_patients())


if __name__ == "__main__":
    print_pediatric_filter_report()
