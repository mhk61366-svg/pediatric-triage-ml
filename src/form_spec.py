"""Nurse-facing form specification.

The form is generated from the curated evidence codes and the DDXPlus
evidence metadata, so the questions, the answer options and the model input
cannot drift apart. Answers are validated and converted back into DDXPlus
evidence tokens (for example ``E_130_@_V_156``), which is exactly the format
the model was trained on.
"""
from __future__ import annotations

from typing import Any

# Follow-up questions that only make sense when their parent is answered "yes".
# (The rash follow-ups only exist in the data when the patient has a rash.)
PARENT_OF: dict[str, str] = {
    code: "E_129"
    for code in ("E_130", "E_131", "E_132", "E_133", "E_134", "E_135", "E_136")
}


def value_label(entry: Any, fallback: str) -> str:
    """Return the English label of one entry of ``value_meaning``."""
    if isinstance(entry, dict):
        for key in ("en", "EN", "english"):
            if key in entry:
                return str(entry[key])
        return fallback
    if isinstance(entry, str):
        return entry
    return fallback


def build_form_spec(evidences: dict[str, Any], codes: tuple[str, ...]) -> list[dict]:
    """Build one form field per curated evidence code."""
    code_set = set(codes)
    spec: list[dict] = []
    for code in codes:
        meta = evidences[code]
        data_type = meta.get("data_type", "B")
        parent = PARENT_OF.get(code)
        field: dict[str, Any] = {
            "code": code,
            "question": meta.get("question_en", code),
            "is_antecedent": bool(meta.get("is_antecedent", False)),
            "parent": parent if parent in code_set else None,
        }
        if data_type == "B":
            field["kind"] = "binary"
        else:
            values = [str(v) for v in (meta.get("possible-values") or [])]
            if values and all(v.lstrip("-").isdigit() for v in values):
                ints = [int(v) for v in values]
                field.update(kind="scale", min=min(ints), max=max(ints))
            else:
                meaning = meta.get("value_meaning") or {}
                field["kind"] = "multi_choice" if data_type == "M" else "single_choice"
                field["options"] = [
                    {"value": v, "label": value_label(meaning.get(v), v)}
                    for v in values
                ]
        spec.append(field)
    return spec


def _is_answered(field: dict, value: Any) -> bool:
    kind = field["kind"]
    if kind == "binary":
        return value is True
    if kind == "scale":
        return value is not None
    return bool(value)


def validate_answers(answers: dict[str, Any], spec: list[dict]) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    by_code = {f["code"]: f for f in spec}
    errors: list[str] = []
    for code, value in answers.items():
        field = by_code.get(code)
        if field is None:
            errors.append(f"{code}: unknown question")
            continue
        kind = field["kind"]
        if kind == "binary":
            if not isinstance(value, bool):
                errors.append(f"{code}: expected true or false")
        elif kind == "scale":
            ok = (isinstance(value, int) and not isinstance(value, bool)
                  and field["min"] <= value <= field["max"])
            if not ok:
                errors.append(f"{code}: expected an integer from "
                              f"{field['min']} to {field['max']}")
        elif kind == "single_choice":
            valid = {o["value"] for o in field["options"]}
            if not isinstance(value, str) or value not in valid:
                errors.append(f"{code}: choose one of {sorted(valid)}")
        else:  # multi_choice
            valid = {o["value"] for o in field["options"]}
            if not isinstance(value, list) or any(v not in valid for v in value):
                errors.append(f"{code}: choose any of {sorted(valid)}")
    for code, value in answers.items():
        field = by_code.get(code)
        if field and field["parent"] and _is_answered(field, value):
            if answers.get(field["parent"]) is not True:
                errors.append(f"{code}: only valid when {field['parent']} is true")
    return errors


def answers_to_tokens(answers: dict[str, Any], spec: list[dict]) -> list[str]:
    """Convert validated answers into DDXPlus evidence tokens."""
    by_code = {f["code"]: f for f in spec}
    tokens: list[str] = []
    for code, value in answers.items():
        kind = by_code[code]["kind"]
        if kind == "binary" and value is True:
            tokens.append(code)
        elif kind == "scale" and value is not None:
            tokens.append(f"{code}_@_{value}")
        elif kind == "single_choice" and value:
            tokens.append(f"{code}_@_{value}")
        elif kind == "multi_choice":
            tokens.extend(f"{code}_@_{v}" for v in (value or []))
    return tokens
