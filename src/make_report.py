"""Generate the plain-language performance summary for junior medical staff.

    python -m src.make_report

Reads : validation split, models/tuned_*.joblib, models/final_model.joblib,
        results/final_test_metrics.json, results/bias_validation.json, results/latency.json
Writes: reports/performance_summary.md
The test split is NOT loaded here (its numbers come from final_test_metrics.json).
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MAX_AGE, RISK_TIER_MAP
from src.data import filter_pediatric, load_validate_patients
from src.predict import Predictor

ROOT = Path(__file__).resolve().parent.parent
RESULTS, MODELS, REPORTS = ROOT / "results", ROOT / "models", ROOT / "reports"
NAMES = {"tuned_lr": "Logistic Regression", "tuned_rf": "Random Forest",
         "tuned_svm": "Linear SVM (calibrated)"}


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in df.to_numpy())
    return head + rows


def model_comparison() -> pd.DataFrame:
    val = filter_pediatric(load_validate_patients(), max_age=MAX_AGE)
    X, y = val[["AGE", "SEX", "EVIDENCES"]], val["PATHOLOGY"].map(RISK_TIER_MAP).to_numpy()
    rows = []
    for key, label in NAMES.items():
        path = MODELS / f"{key}.joblib"
        if not path.exists():
            continue
        pred = joblib.load(path)["pipeline"].predict(X)
        high = y == "High"
        rows.append({"Model": label,
                     "Children sorted into the right group": pct((pred == y).mean()),
                     "High-Risk children caught": f"{int((pred[high] == 'High').sum())} of {int(high.sum())}"})
    return pd.DataFrame(rows)


def top_questions(n: int = 8) -> pd.DataFrame:
    p = Predictor(MODELS / "final_model.joblib")
    totals: dict[str, float] = {}
    for name, imp in p._importance.items():
        if name.startswith(("bin__", "ord__")):
            code = name.split("__", 1)[1]
        elif name.startswith("tok__"):
            code = name[5:].split("_@_")[0]
        else:
            continue                                   # age, sex, counts
        totals[code] = totals.get(code, 0.0) + float(imp)
    top = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:n]
    return pd.DataFrame([{"Question": p.evidences[c].get("question_en", c),
                          "Relative importance": f"{v * 100:.1f}%"} for c, v in top])


def main() -> None:
    test = json.loads((RESULTS / "final_test_metrics.json").read_text())
    bias = json.loads((RESULTS / "bias_validation.json").read_text())
    lat = json.loads((RESULTS / "latency.json").read_text())

    cm = test["confusion_matrix"]["matrix"]          # rows true High, Moderate, Low
    n_high = sum(cm[0])
    caught = cm[0][0]
    mod_to_low, low_to_mod = cm[1][2], cm[2][1]

    cond = pd.DataFrame([
        {"Condition": c, "Children": v["cases"],
         "Caught as High risk": f"{round(v['cases'] * v['recall'])} ({pct(v['recall'])})"}
        for c, v in test["per_condition_high_risk_recall"].items()])

    small = [c for c, v in test["per_condition_high_risk_recall"].items() if v["cases"] < 50]
    small_note = ("; ".join(f"{c} has only {test['per_condition_high_risk_recall'][c]['cases']} test "
                            "children, so its result is less certain than the others"
                            for c in small) + ".") if small else ""

    b = pd.DataFrame(bias["before"])
    groups = pd.DataFrame({
        "Group": b["group"].str.replace("sex=", "Sex: ").str.replace("age=", "Age: "),
        "Children": b["n"], "Sorted correctly": b["accuracy"].map(pct),
        "High-Risk caught": b["high_recall"].map(pct)})
    largest_gap = max(v["gap"] for v in bias["gaps_before"].values())

    lib, api = lat["library"]["overall"], (lat["api"] or {}).get("overall")
    speed = (f"On an ordinary computer (no graphics card) the tool answers in about "
             f"{lib['mean_ms']:.0f} ms on average and in under {lib['p95_ms']:.0f} ms for 95% of requests"
             + (f"; through the web interface the figures are {api['mean_ms']:.0f} ms and "
                f"{api['p95_ms']:.0f} ms." if api else ".")
             + " The requirement was 2 seconds, and this includes the explanation of the answer.")

    text = f"""# Pediatric Risk Triage Tool: Performance Summary

*For clinical and nursing staff. Generated automatically from the project's result files on
{datetime.date.today().isoformat()}.*

## What the tool does

It takes a child's age (0 to 12), sex and the symptoms a nurse ticks, and suggests one of three
risk groups: **High, Moderate or Low**. It also shows how sure it is and the answers that pushed
the result most. **It is decision support only. It is not a diagnosis and must never replace
clinical judgement.**

## How well it worked on children it had never seen

The tool was tested once on {test['rows']:,} children that were kept aside and never used for building
it.

- **{pct(test['accuracy'])}** were placed in the correct risk group.
- **High risk is the group that matters most.** Of {n_high:,} High-Risk children the tool caught
  **{caught:,}** ({pct(test['high_risk_recall'], 2)}). The requirement was at least 92%.
- **{n_high - caught} High-Risk children were missed** ({cm[0][1]} placed in Moderate and {cm[0][2]}
  in Low). Cases like these are why a nurse's own judgement always comes first.
- **The most common mistake** is mixing up Moderate and Low ({mod_to_low} Moderate children placed
  in Low and {low_to_mod} Low children placed in Moderate). Both are lower-urgency groups.

High-Risk conditions, one by one (test children):

{md_table(cond)}
{small_note}

## Which model was chosen

Three kinds of model were compared on the same data. All three found nearly all High-Risk
children. The Random Forest was chosen because it separated Moderate from Low best.

{md_table(model_comparison())}
## Is it fair across children?

Results were compared for girls and boys and for three age groups. The largest difference was
**{largest_gap * 100:.1f} percentage points**; the alert level was 5. The lowest High-Risk
detection rate in any group was {pct(b['high_recall'].min())} on the comparison data.

{md_table(groups)}
## Which answers matter most

{md_table(top_questions())}
## Speed

{speed}

## Limits and safe use

- The data is **synthetic** (computer-generated medical records), so the near-perfect scores say
  how well the tool learned those records. Real hospital data would be messier and results lower.
- The Moderate and Low groups follow a provisional rule based on a severity score. A hospital
  would need to confirm them.
- Confidence figures are not calibrated probabilities. A high figure does not guarantee a
  correct group.
- Unticked questions are treated as "not present". Tick everything that applies.
- Always use clinical judgement. Treat a Low result as support, not reassurance.
"""
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "performance_summary.md").write_text(text, encoding="utf-8")
    print("saved reports/performance_summary.md")


if __name__ == "__main__":
    main()
