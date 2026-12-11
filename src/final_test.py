"""THE single evaluation on the TEST split. Run it once, after the model is frozen.

    python -m src.final_test

Writes results/final_test_metrics.json. Refuses to run a second time unless
--force is given (a forced rerun is recorded in the file).
Nothing is tuned or decided from these numbers (DESIGN.md section 6).
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

import src.data as data
from src.config import HIGH_RISK_CONDITIONS, MAX_AGE, RISK_TIER_MAP

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "final_model.joblib"
OUT_PATH = ROOT / "results" / "final_test_metrics.json"
LABELS = ["High", "Moderate", "Low"]
RECALL_TARGET, ACCURACY_TARGET = 0.92, 0.85


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    previous = None
    if OUT_PATH.exists():
        if not args.force:
            raise SystemExit("final_test_metrics.json already exists. The test split is used once. "
                             "Use --force only if you will record the rerun in the report.")
        previous = json.loads(OUT_PATH.read_text())

    loader = getattr(data, "load_test_patients", None)
    if loader is None:
        raise SystemExit("src/data.py has no load_test_patients(); find the test loader's name "
                         "and edit the line above.")
    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["pipeline"]

    test = data.filter_pediatric(loader(), max_age=MAX_AGE)
    y = test["PATHOLOGY"].map(RISK_TIER_MAP)
    if y.isna().any():
        raise SystemExit("RISK_TIER_MAP is missing conditions")
    pred = pipe.predict(test[["AGE", "SEX", "EVIDENCES"]])
    y_arr = y.to_numpy()

    rep = classification_report(y_arr, pred, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_arr, pred, labels=LABELS)
    accuracy = float((pred == y_arr).mean())
    high_recall = float(rep["High"]["recall"])

    per_condition = {}
    for cond in HIGH_RISK_CONDITIONS:
        m = (test["PATHOLOGY"] == cond).to_numpy()
        per_condition[cond] = {"cases": int(m.sum()),
                               "recall": float((pred[m] == "High").mean()) if m.sum() else None}

    result = {
        "split": "test", "rows": int(len(test)),
        "model": bundle["meta"].get("name"), "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "accuracy": accuracy, "macro_f1": float(rep["macro avg"]["f1-score"]),
        "per_class": {c: {k: float(rep[c][k]) for k in ("precision", "recall", "f1-score")}
                      | {"support": int(rep[c]["support"])} for c in LABELS},
        "high_risk_recall": high_recall, "high_risk_precision": float(rep["High"]["precision"]),
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
        "per_condition_high_risk_recall": per_condition,
        "constraints": {
            "high_risk_recall": {"target": RECALL_TARGET, "value": high_recall,
                                 "pass": bool(high_recall >= RECALL_TARGET)},
            "accuracy": {"target": ACCURACY_TARGET, "value": accuracy,
                         "pass": bool(accuracy >= ACCURACY_TARGET)},
        },
    }
    if previous is not None:
        result["forced_rerun"] = True
        result["previous_run"] = previous

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2))
    pd.set_option("display.width", 200)
    print(f"TEST rows: {len(test)} | model: {result['model']}")
    print(f"accuracy {accuracy:.4f} | macro-F1 {result['macro_f1']:.4f} | "
          f"High recall {high_recall:.4f} | High precision {result['high_risk_precision']:.4f}")
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))
    for cond, v in per_condition.items():
        print(f"  {cond:15s} cases={v['cases']:4d} recall={v['recall']}")
    for name, c in result["constraints"].items():
        print(f"  constraint {name}: {c['value']:.4f} vs {c['target']} -> {'PASS' if c['pass'] else 'FAIL'}")
    print("saved results/final_test_metrics.json  (do not change the model after this)")


if __name__ == "__main__":
    main()
