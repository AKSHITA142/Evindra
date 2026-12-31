"""Gate C. Review the results, change a decision and run again."""

import contextlib
import io
import math

from .features import prepare_features
from .helpers import record
from .models import clearly_better
from .plan import BINARY_METRICS, METRICS
from .prompts import ask, gate
from .ranking import figure, recommend_models, show_models

MEANING = {
    "mean": "fill blanks with the average", "median": "fill blanks with the middle value", "zero": "fill blanks with 0",
    "mode": "fill blanks with the most common value", "mean_flag": "average, plus a was-missing column",
    "median_flag": "middle value, plus a was-missing column", "mode_flag": "most common value, plus a was-missing column",
    "flag_only": "keep only whether it was blank", "unknown": "blanks become their own group", "knn": "estimate blanks from related columns",
    "keep": "leave it as it is", "cap": "limit extreme values", "log": "logarithm, shortens a long tail", "yeo_johnson": "reshape towards an even spread",
    "onehot": "one 0/1 column per value", "onehot_rare": "one 0/1 column per value, rare values grouped", "frequency": "how common each value is",
    "by_version": "0/1 columns for linear, how common for tree", "standard": "average 0, spread 1", "robust": "scale that ignores extremes",
    "minmax": "squeeze between 0 and 1", "number": "an amount", "category": "a code or group", "leave_out": "do not use this column",
    "add": "create this column", "skip": "do not do this", "pca": "combine columns into fewer",
    "AI settings": "settings tuned by the AI", "start values": "the standard settings",
}


def review_items(result):
    """Every decision that can be changed. Those of the AI and the safe defaults come first."""
    ready, models, items = result.ready, result.models, {}
    fixed = ready["fixed"]
    for d in ready["decisions"]:
        options = tuple(d["options_considered"])
        if len(options) < 2 or (d["column"] in ready["left_out"] and (d["step"] != "columns" or d["column"] in fixed)):
            continue
        items[(d["step"], d["column"])] = {**{k: d[k] for k in ("step", "column", "chosen", "reason", "decided_by", "confidence")}, "options": options}
    for n in ready["facts"]:
        items.setdefault(("columns", n), {
            "step": "columns", "column": n, "chosen": "keep", "reason": "Nothing speaks against it.", "decided_by": "rule", "confidence": None,
            "options": ("keep", "leave_out"),
        })
    if models:
        task = result.manifest["goal"]["task"]
        two = result.y_train is not None and result.y_train.nunique() == 2
        items[("metric", "*")] = {
            "step": "metric", "column": "*", "chosen": models["metric"], "reason": "Confirmed at Gate B or in box 3.", "decided_by": "user", "confidence": None,
            "options": tuple(m for m in METRICS[task] if two or m not in BINARY_METRICS),
        }
        for d in models["decisions"]:
            if d["step"] == "tuning" and (d["decided_by"] == "AI" or d["chosen"] == "start values"):
                by_ai = d["decided_by"] == "AI"
                items[("tuning", d["item"])] = {
                    "step": "tuning", "column": d["item"], "chosen": "AI settings" if by_ai else "start values", "reason": d["reason"],
                    "decided_by": d["decided_by"], "confidence": None, "options": ("AI settings", "start values"),
                }
    order = {"AI": 0, "rule default": 1}
    return sorted(items.values(), key=lambda d: order.get(d["decided_by"], 2))


def where(item):
    return item["step"] if item["column"] == "*" else f"{item['column']} • {item['step']}"


def show_review(result, items, everything=False):
    def line(i, d):
        sure = "" if d["confidence"] is None else f", {d['confidence']:.0%} sure"
        by = {"AI": "review, AI" + sure, "rule default": "review, safe default", "user": "you", "rule": "rule"}[d["decided_by"]]
        print(f"  {i}. {where(d)} • {d['chosen']} • {by}")
        print(f"       {d['reason']}")

    print("\nGATE C   /   Review the results")
    if result.models:
        m = result.models
        word = "Recommended" if m["beats_baseline"] else "Best of the list, but not recommended"
        print(f"{word} • {m['ranking'].model[0]} • {m['metric']} {figure(m['ranking'].cv_mean[0])} in cross-validation, {'shuffled data' if m['clustering'] else 'simple guessing'} {figure(m['baseline_cv'])}")
    else:
        print("No model result yet. Run step 3 first if you want the ranking.")
    for c in result.review.get("changes", []):
        print("Changed by you •", change_text(c))
    marked = [d for d in items if d["decided_by"] in ("AI", "rule default")]
    print("\nPlease review • not settled by a fixed rule" if marked else "\nFixed rules or you settled every decision.")
    for i, d in enumerate(items, 1):
        if d in marked:
            line(i, d)
    if everything:
        print("\nSettled by fixed rules or by you")
        for i, d in enumerate(items, 1):
            if d not in marked:
                line(i, d)
    elif len(items) > len(marked):
        print(f"{len(items) - len(marked)} more decisions were made by fixed rules or by you. Enter all to see them.")


def change_text(c):
    text = f"{where(c)} • {c['before']} → {c['after']}"
    if c.get("score_after") is not None and c.get("score_before") is not None:
        text += f" • {c['metric']} {figure(c['score_before'])} → {figure(c['score_after'])}"
    return text + (f" • {c['verdict']}" if c.get("verdict") else "")


def pick_changes(items):
    """Collect one or more changes. Enter finishes."""
    changes = {}
    names = {d["column"] for d in items if d["column"] != "*"}
    while True:
        entered = ask("Number or column name to change • Enter when done")
        if not entered:
            return changes
        # A heading such as 2020 wins over the number of a decision.
        found = [i for i, d in enumerate(items) if entered == d["column"] or (d["column"] == "*" and entered.lower() == d["step"])] if entered in names or not entered.isdigit() else []
        if not found and entered.isdigit() and 1 <= int(entered) <= len(items):
            found = [int(entered) - 1]
        if not found:
            print("Not found. Enter a number from the list or an exact column name.")
            continue
        if len(found) > 1:
            for i in found:
                print(f"  {i + 1}. {items[i]['step']} • {items[i]['chosen']}")
            allowed = {str(i + 1): i for i in found}
            choice = ask("Which number? • Enter to go back")
            if choice not in allowed:
                continue
            found = [allowed[choice]]
        d = items[found[0]]
        now = changes.get((d["step"], d["column"]), d["chosen"])
        print(f"{where(d)} • now {now}")
        for o in d["options"]:
            if o in MEANING:
                print(f"    {o} = {MEANING[o]}")
        lower = {o.lower(): o for o in d["options"]}
        new = lower[ask("New choice • Enter keeps it", now.lower(), tuple(lower))]
        if new == d["chosen"]:
            changes.pop((d["step"], d["column"]), None)
        else:
            changes[(d["step"], d["column"])] = new


def apply_changes(result, changes):
    """Run again with the user's changes. {(step, column): choice}. Same split and seed, everything else stays.

    The earlier result is kept when the new run is not possible.
    """
    items = {(d["step"], d["column"]): d for d in review_items(result)}
    for key, value in changes.items():
        if key not in items:
            raise ValueError(f"There is no decision {key[0]} for {key[1]}.")
        if value not in items[key]["options"]:
            raise ValueError(f"{value} is not possible for {where(items[key])}. Choose from {', '.join(items[key]['options'])}.")
    changes = {k: v for k, v in changes.items() if v != items[k]["chosen"]}
    if not changes:
        return []
    old_ready, old_models, review = result.ready, result.models, result.review
    prepared = {k: v for k, v in changes.items() if k[0] not in ("metric", "tuning")}
    try:
        if prepared:
            overrides = {n: dict(v) for n, v in old_ready["overrides"].items()}
            for (step, name), value in prepared.items():
                if step == "number type":  # Earlier choices were made for the other type.
                    overrides[name] = {}
            for (step, name), value in prepared.items():
                overrides.setdefault(name, {})[step] = value
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_features(result, overrides, False, previous=old_ready)
        if old_models:
            result.models = {}
            standard = set(old_models["start_values"])
            for (step, name), value in changes.items():
                if step == "tuning":
                    (standard.add if value == "start values" else standard.discard)(name)
            chosen = changes.get(("metric", "*"), old_models["metric"])
            settled = {"metric": chosen, "recommended_metric": old_models["recommended_metric"], "start_values": sorted(standard)}
            with contextlib.redirect_stdout(io.StringIO()):
                recommend_models(result, False, settled)
    except BaseException:
        result.ready, result.models, result.review = old_ready, old_models, review
        raise
    made = []
    used = {(d["step"], d["column"]) for d in result.ready["decisions"] if d["decided_by"] == "user"}
    for (step, name), value in changes.items():
        c = {"step": step, "column": name, "before": items[(step, name)]["chosen"], "after": value, "before_by": items[(step, name)]["decided_by"], "decided_by": "user"}
        if step not in ("metric", "tuning") and (step, name) not in used:
            c["verdict"] = "no effect, because another change made it unnecessary"
        made.append(c)
    if old_models:
        same = old_models["metric"] == result.models["metric"]
        a, b = old_models["fold_scores"], result.models["fold_scores"]
        comparable = same and not old_models["clustering"] and len(a) == len(b) and old_models["cv_rows"] == result.models["cv_rows"]
        if comparable:
            metric = result.models["metric"]
            verdict = "better" if clearly_better(metric, b, a) else "worse" if clearly_better(metric, a, b) else "about the same"
        else:
            verdict = "" if same else "a different metric, so the scores cannot be compared"
            if same:
                verdict = "the scores cannot be compared directly"
        # Changes made together share one result.
        made[-1].update(metric=result.models["metric"], score_before=old_models["ranking"].cv_mean[0] if comparable else None, score_after=result.models["ranking"].cv_mean[0] if comparable else None)
        made[-1]["verdict"] = "; ".join(v for v in (made[-1].get("verdict"), verdict) if v)
        if len(made) > 1 and comparable:
            made[-1]["verdict"] += ", all changes of this round together"
        for c in made[:-1]:
            c.setdefault("verdict", "together with the next change")
        for c in made:
            for k in ("score_before", "score_after"):
                if c.get(k) is not None:
                    c[k] = float(c[k]) if math.isfinite(c[k]) else None
    result.review = {"confirmed": False, "changes": review.get("changes", []) + made}
    record(result.manifest["history"], "gate C changes", changes=made, test_uses=result.test_uses)
    return made


def review_results(result):
    """Gate C. The user confirms the results, or changes decisions and runs again."""
    if result is None or not result.ready:
        print("Run steps 1 and 2 first.")
        return
    earlier = []
    items = review_items(result)
    show_review(result, items)
    while True:
        payload = {"changes": len(result.review.get("changes", []))}
        choice = gate("C", result.manifest["history"], payload, ("all", "undo") if earlier else ("all",))
        if choice == "yes":
            result.review = {"changes": result.review.get("changes", []), "confirmed": True}
            print("\nResults confirmed • run step 5 to export the files and the report")
            return
        if choice == "all":
            show_review(result, items, True)
            continue
        if choice == "undo":
            result.ready, result.models, result.review = earlier.pop()
            print("\nThe last round of changes was undone.")
        else:
            changes = pick_changes(items)
            if not changes:
                print("Nothing changed.")
                continue
            before = result.ready, result.models, result.review
            print("Running again with the same split and seed." + (" This takes about as long as step 3." if result.models else ""))
            try:
                made = apply_changes(result, changes)
            except ValueError as exc:
                print("This change is not possible.", exc, "The earlier result stays.")
                continue
            earlier.append(before)
            print("\nWhat changed")
            for c in made:
                print("  " + change_text(c))
            for name, v in result.ready["versions"].items():
                print(f"  {name}-ready • {before[0]['versions'][name]['train'].shape[1]} → {v['train'].shape[1]} columns")
            fresh = [w for w in result.ready["warnings"] + result.ready["notes"] if w not in before[0]["warnings"] + before[0]["notes"]]
            for w in fresh:
                print("  Warning • " + w)
            if result.models:
                show_models(result.models)
        items = review_items(result)
        show_review(result, items)
