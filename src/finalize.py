"""Freeze the final model.

    python -m src.finalize --source tuned_rf          # or rf_mitigated

Copies models/<source>.joblib to models/final_model.joblib and writes
models/final_model_meta.json. No retraining, no data is loaded. Run this BEFORE
the single test evaluation and commit afterwards (tag: pre-test).
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
from pathlib import Path

import sklearn

ROOT = Path(__file__).resolve().parent.parent
MODELS, RESULTS = ROOT / "models", ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="file name in models/ without .joblib")
    args = ap.parse_args()

    src = MODELS / f"{args.source}.joblib"
    if not src.exists():
        raise SystemExit(f"not found: {src}")
    if (RESULTS / "final_test_metrics.json").exists():
        print("WARNING: the test split was already evaluated. Changing the final model now "
              "must be recorded in the report (DESIGN.md section 6).")
    shutil.copyfile(src, MODELS / "final_model.joblib")
    meta = {"source": args.source, "frozen": datetime.datetime.now().isoformat(timespec="seconds"),
            "sklearn": sklearn.__version__, "threshold": None}
    (MODELS / "final_model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"final model = {args.source} -> models/final_model.joblib")


if __name__ == "__main__":
    main()
