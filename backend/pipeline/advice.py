"""Suggestions for the target, the column types and the rules, before the split."""

import math
import re

from .chatgpt import ai_object
from .helpers import short
from .quality import NUMERIC, tokens


def local_candidates(schema, statement):
    # Score all headings first. Merely being mentioned as an input earns no points.
    text = " ".join(statement.casefold().split())
    match = re.search(
        r"\b(?:predict|estimate|forecast|classify|predicting|predicts|detect|identify|determine|find|know|whether)\b"
        r"\s+(.{1,140})",
        text,
    )
    aim = (
        re.split(r"\b(?:using|from|based on|given|with)\b|[.,;]", match.group(1))[0]
        if match
        else ""
    )
    ranked = []
    for name, kind in schema.items():
        if kind in {"id", "empty", "metadata"}:
            continue
        w = tokens(name)
        score = 0
        reason = ""
        if name.casefold() in {"y", "target", "label", "outcome", "response", "class"}:
            score = 3
            reason = "The heading conventionally identifies a response."
        if aim and w and w <= tokens(aim):
            score = 6 + len(w)
            reason = "The stated prediction objective explicitly names this field."
        if score:
            ranked.append((score, {"column": name, "reason": reason}))
    if not ranked:
        # Nothing was named, so offer clearly marked guesses. The user still decides.
        usual = {
            "churn", "churned", "survived", "default", "defaulted", "fraud", "late", "delayed",
            "price", "sales", "approved", "status", "diagnosis", "outcome", "result", "score",
        }
        usable = [n for n, k in schema.items() if k not in {"id", "empty", "metadata", "text", "date"}]
        for name in usable:
            if tokens(name) & usual:
                ranked.append((2, {"column": name, "reason": "A guess. This heading is often a target."}))
        if usable and usable[-1] not in [p["column"] for _, p in ranked]:
            ranked.append((1, {"column": usable[-1], "reason": "A guess. The last column is often the target."}))
    ranked.sort(key=lambda x: -x[0])
    return [p for _, p in ranked[:3]]


def suggest_goal(schema, statement, mode, generate, unique=None):
    columns = {n: {"type": k, "different_values": unique[n]} for n, k in schema.items()} if unique else schema
    payload = {"mode": mode, "problem": statement, "columns": columns}
    if generate:
        try:
            obj = ai_object(
                generate,
                "Write a concise dataset brief that says what the data is about and which preprocessing "
                "suits it. Rank ONLY fields that directly answer the stated question. "
                "Do not invent alternate business questions or suggest inputs or proxies. No targets for "
                "unsupervised. Give zero to three candidates, only one if unambiguous. Use exact headings. "
                'Return {"brief":"...", "targets":[{"column":"...","reason":"..."}]}.',
                payload,
            )
            brief = short(obj.get("brief"), 900)
            if not brief or not isinstance(obj.get("targets", []), list):
                raise ValueError("Invalid brief")
            picks = {}
            for item in obj.get("targets", []):
                if mode == "unsupervised" or not isinstance(item, dict):
                    continue
                col = item.get("column")
                why = short(item.get("reason"))
                if isinstance(col, str) and col in schema and schema[col] != "empty" and why:
                    picks.setdefault(col, {"column": col, "reason": why})
            return {"source": "ChatGPT", "brief": brief, "targets": list(picks.values())[:3]}
        except Exception as exc:
            source = "Local rules • AI response unavailable (" + type(exc).__name__ + ")"
    else:
        source = "Local rules"
    return {
        "source": source,
        "brief": statement or f"Tabular data with {len(schema)} fields.",
        "targets": [] if mode == "unsupervised" else local_candidates(schema, statement),
    }


def clean_rule(rule, kind):
    if not isinstance(rule, dict):
        raise ValueError("A rule must be an object.")
    if not rule:
        return {}
    allowed = (
        {"above", "min", "max", "integer"}
        if kind in NUMERIC
        else {"not_future"}
        if kind == "date"
        else set()
    )
    if set(rule) - allowed:
        raise ValueError("Unsupported operator for this type.")
    result = {}
    for k, v in rule.items():
        if v is None:
            continue
        if k in {"integer", "not_future"}:
            if type(v) != bool:
                raise ValueError("Expected a boolean.")
            if v:
                result[k] = True
        elif type(v) in (int, float) and math.isfinite(v):
            result[k] = v
        else:
            raise ValueError("Bounds must be finite numbers.")
    if result.get("min", -math.inf) > result.get("max", math.inf):
        raise ValueError("Minimum exceeds maximum.")
    return result


def column_advice(schema, goal, generate):
    notes = {}
    errors = []
    fields = [c for c in schema if c != goal.target]
    if generate:
        for start in range(0, len(fields), 24):
            group = fields[start : start + 24]
            payload = {
                "brief": goal.brief,
                "task": goal.task,
                "target": goal.target,
                "fields": {n: schema[n] for n in group},
            }
            try:
                out = ai_object(
                    generate,
                    'For every feature return a concise note as {"fields":[{"column":"exact name",'
                    '"meaning":"...","risk":"low|review|high","why":"...","rule":{}}]}. '
                    "Suggest only unambiguous physical constraints. For numeric fields rule can contain "
                    '"min" or "max" as numbers or "integer" as a boolean. Dates can have "not_future" '
                    "as a boolean only when justified. Otherwise use {}. No default restrictions. "
                    "Assess information unavailable at prediction time. Never specify transformations.",
                    payload,
                )
                if not isinstance(out.get("fields"), list):
                    raise ValueError("Missing fields")
                for item in out["fields"]:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("column")
                    if not isinstance(name, str) or name not in group or name in notes:
                        continue
                    risk = item.get("risk")
                    if risk not in ("low", "review", "high"):
                        risk = "review"
                    try:
                        rule = clean_rule(item.get("rule", {}), schema[name])
                    except (ValueError, OverflowError):
                        errors.append(f"Rejected an invalid rule for {name}")
                        rule = {}
                    notes[name] = {
                        "meaning": short(item.get("meaning")),
                        "risk": risk,
                        "why": short(item.get("why")),
                        "rule": rule,
                    }
            except Exception as exc:
                errors.append(
                    f"Column advice unavailable for batch {1 + start // 24} ({type(exc).__name__})"
                )
    return {"notes": notes, "warnings": errors, "unreviewed": [n for n in fields if n not in notes]}


def show_notes(advice):
    for msg in advice["warnings"]:
        print(msg)
    if advice["notes"]:
        print("\nAI notes for review")
        for name, note in advice["notes"].items():
            print(f"  {name} [{note['risk']}] {note['meaning']} {note['why']}")
    if advice["unreviewed"]:
        print("Fields without AI review", len(advice["unreviewed"]))
