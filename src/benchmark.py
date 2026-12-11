"""End-to-end latency benchmark (DESIGN.md section 7).

    python -m src.benchmark                          # library path
    python -m src.benchmark --url http://127.0.0.1:8000   # also through the running API

Times the full path: answers -> tokens -> features -> probabilities -> confidence
-> top-3 explanation. CPU only; warm-up calls are excluded. Writes results/latency.json.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from src.predict import Predictor

ROOT = Path(__file__).resolve().parent.parent
WARMUP, CALLS = 20, 200


def make_payloads(spec: list[dict]) -> dict[str, dict]:
    """Five patients of increasing complexity, built from the form spec."""
    binary = [f["code"] for f in spec if f["kind"] == "binary" and f["parent"] is None]
    payloads = {
        "no_answers": {},
        "3_answers": {c: True for c in binary[:3]},
        "8_answers": {c: True for c in binary[:8]},
        "all_binary": {c: True for c in binary},
    }
    rash = {}
    gate = next((f for f in spec if f["code"] == "E_129"), None)
    if gate:
        rash["E_129"] = True
        for f in spec:
            if f["parent"] == "E_129":
                if f["kind"] == "scale":
                    rash[f["code"]] = (f["min"] + f["max"]) // 2
                elif f["kind"] == "single_choice":
                    rash[f["code"]] = f["options"][0]["value"]
                elif f["kind"] == "multi_choice":
                    rash[f["code"]] = [f["options"][0]["value"]]
                elif f["kind"] == "binary":
                    rash[f["code"]] = True
    payloads["rash_with_followups"] = rash
    return payloads


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"mean_ms": round(float(a.mean()), 2), "median_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2), "max_ms": round(float(a.max()), 2)}


def post(url: str, body: dict) -> None:
    req = urllib.request.Request(url.rstrip("/") + "/predict", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        r.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="path to a .joblib bundle (default: final model)")
    ap.add_argument("--url", default=None, help="running API base URL, e.g. http://127.0.0.1:8000")
    args = ap.parse_args()

    predictor = Predictor(Path(args.model)) if args.model else Predictor()
    payloads = make_payloads(predictor.spec)
    result = {"model": predictor.model_meta.get("name"), "explanation_included": True,
              "warmup": WARMUP, "calls": CALLS, "library": {}, "api": {}}

    all_lib = []
    for name, answers in payloads.items():
        for _ in range(WARMUP):
            predictor.predict(5, "F", answers)
        times = []
        for _ in range(CALLS):
            t0 = time.perf_counter()
            predictor.predict(5, "F", answers)
            times.append((time.perf_counter() - t0) * 1000)
        result["library"][name] = stats(times)
        all_lib += times
    result["library"]["overall"] = stats(all_lib)

    if args.url:
        all_api = []
        for name, answers in payloads.items():
            body = {"age": 5, "sex": "F", "answers": answers}
            for _ in range(WARMUP):
                post(args.url, body)
            times = []
            for _ in range(CALLS):
                t0 = time.perf_counter()
                post(args.url, body)
                times.append((time.perf_counter() - t0) * 1000)
            result["api"][name] = stats(times)
            all_api += times
        result["api"]["overall"] = stats(all_api)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "latency.json").write_text(json.dumps(result, indent=2))
    for path in ("library", "api"):
        if result[path]:
            print(f"\n[{path}]  limit 2000 ms")
            for name, s in result[path].items():
                print(f"  {name:22s} mean {s['mean_ms']:8.2f}  p95 {s['p95_ms']:8.2f}  max {s['max_ms']:8.2f} ms")
    print("\nsaved results/latency.json")


if __name__ == "__main__":
    main()
