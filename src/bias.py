"""Bias analysis on the VALIDATION split (never test) plus one mitigation experiment.

    python -m src.bias --model tuned_rf [--weight 2.0]

Groups: sex (F, M) and age band (0-4, 5-8, 9-12).
Per group: n, accuracy, macro-F1, High-Risk recall.
Gap = best group minus worst group inside one attribute; gaps above 5 percentage
points are flagged (DESIGN.md section 10).

Mitigation: refit the same tuned pipeline on the TRAIN split with a higher
sample weight on the worst-scoring group, then compare every group before/after.
Writes results/bias_validation.json and models/rf_mitigated.joblib.
Adopting the mitigated model is Hamad's decision (use src.finalize).
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from src.config import MAX_AGE, RISK_TIER_MAP
from src.data import filter_pediatric, load_train_patients, load_validate_patients
from src.pipeline import age_band

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"
LABELS = ["High", "Moderate", "Low"]
GAP_FLAG = 0.05          # 5 percentage points
AGE_GROUPS = ("0-4", "5-8", "9-12")


def prepare(df: pd.DataFrame):
    """Features frame and risk-tier target."""
    X = df[["AGE", "SEX", "EVIDENCES"]]
    y = df["PATHOLOGY"].map(RISK_TIER_MAP)
    if y.isna().any():
        raise ValueError("RISK_TIER_MAP is missing conditions")
    return X, y


def group_masks(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean mask per group."""
    masks = {f"sex={s}": (X["SEX"] == s).to_numpy() for s in ("F", "M")}
    bands = X["AGE"].map(age_band)
    for b in AGE_GROUPS:
        masks[f"age={b}"] = (bands == b).to_numpy()
    return masks


def group_metrics(X: pd.DataFrame, y: pd.Series, pred) -> pd.DataFrame:
    """One row per group."""
    y = y.to_numpy()
    pred = np.asarray(pred)
    rows = []
    for name, m in group_masks(X).items():
        high = m & (y == "High")
        rows.append({
            "group": name,
            "n": int(m.sum()),
            "n_high": int(high.sum()),
            "accuracy": float(accuracy_score(y[m], pred[m])),
            "macro_f1": float(f1_score(y[m], pred[m], labels=LABELS,
                                       average="macro", zero_division=0)),
            "high_recall": float((pred[high] == "High").mean()) if high.sum() else float("nan"),
        })
    return pd.DataFrame(rows).set_index("group")


def gaps(table: pd.DataFrame) -> dict:
    """Best-minus-worst gap per attribute and metric, with the 5 pp flag."""
    out = {}
    for attr in ("sex", "age"):
        sub = table[table.index.str.startswith(attr + "=")]
        for metric in ("accuracy", "macro_f1", "high_recall"):
            gap = float(sub[metric].max() - sub[metric].min())
            out[f"{attr}:{metric}"] = {"gap": round(gap, 4), "flag_over_5pp": bool(gap > GAP_FLAG)}
    return out


def overall(y: pd.Series, pred) -> dict:
    y = y.to_numpy()
    pred = np.asarray(pred)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "high_recall": float((pred[y == "High"] == "High").mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tuned_rf", help="file name in models/ without .joblib")
    ap.add_argument("--weight", type=float, default=2.0, help="sample weight for the worst group")
    args = ap.parse_args()

    bundle = joblib.load(MODELS / f"{args.model}.joblib")
    pipe = bundle["pipeline"]

    val = filter_pediatric(load_validate_patients(), max_age=MAX_AGE)
    X_va, y_va = prepare(val)
    before = group_metrics(X_va, y_va, pipe.predict(X_va))
    before_all = overall(y_va, pipe.predict(X_va))

    pd.set_option("display.width", 200)
    print(f"=== BEFORE mitigation ({args.model}, validation) ===")
    print(before.round(4))
    print("overall:", {k: round(v, 4) for k, v in before_all.items()})
    gap_before = gaps(before)
    for k, v in gap_before.items():
        print(f"  gap {k:24s} {v['gap']*100:5.2f} pp {'<-- FLAG' if v['flag_over_5pp'] else ''}")

    worst = before["macro_f1"].idxmin()
    print(f"\nworst group by macro-F1: {worst}  -> weight x{args.weight}")

    train = filter_pediatric(load_train_patients(), max_age=MAX_AGE)
    X_tr, y_tr = prepare(train)
    weights = np.where(group_masks(X_tr)[worst], args.weight, 1.0)
    mitigated = clone(pipe)
    mitigated.fit(X_tr, y_tr, model__sample_weight=weights)

    pred_m = mitigated.predict(X_va)
    after = group_metrics(X_va, y_va, pred_m)
    after_all = overall(y_va, pred_m)
    print(f"\n=== AFTER mitigation (sample weight x{args.weight} on {worst}) ===")
    print(after.round(4))
    print("overall:", {k: round(v, 4) for k, v in after_all.items()})
    gap_after = gaps(after)
    for k, v in gap_after.items():
        print(f"  gap {k:24s} {v['gap']*100:5.2f} pp {'<-- FLAG' if v['flag_over_5pp'] else ''}")

    delta = (after["macro_f1"] - before["macro_f1"]).round(4)
    print("\nmacro-F1 change per group:\n", delta.to_string())
    adopt = (after_all["macro_f1"] >= before_all["macro_f1"] - 0.002
             and after_all["high_recall"] >= before_all["high_recall"] - 0.002
             and after.loc[worst, "macro_f1"] > before.loc[worst, "macro_f1"])
    print("\nSuggested rule (overall macro-F1 and High recall not worse by more than 0.002, "
          f"worst group improved): {'ADOPT' if adopt else 'DO NOT ADOPT'}")

    RESULTS.mkdir(exist_ok=True)
    out = {
        "split": "validation", "source_model": args.model, "worst_group": worst,
        "weight": args.weight, "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "before": before.reset_index().to_dict("records"), "before_overall": before_all,
        "after": after.reset_index().to_dict("records"), "after_overall": after_all,
        "gaps_before": gap_before, "gaps_after": gap_after,
        "suggested_adopt": bool(adopt),
    }
    (RESULTS / "bias_validation.json").write_text(json.dumps(out, indent=2))
    joblib.dump({"pipeline": mitigated,
                 "meta": {**bundle["meta"], "name": "rf_mitigated",
                          "mitigation": f"sample_weight x{args.weight} on {worst}"}},
                MODELS / "rf_mitigated.joblib")
    print("\nsaved results/bias_validation.json and models/rf_mitigated.joblib")


if __name__ == "__main__":
    main()
