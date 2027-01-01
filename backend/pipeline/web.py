"""The pipeline for the website. It asks the same questions as main.py, but on a page instead of in a terminal.

    python -m pipeline.web <work folder>

Each run works up to the next question, saves everything in the work folder and ends. The website shows the
question, writes the answer into the folder and starts the next run. Files in the work folder:

    input.json     the file and the user's first answers, written by the website
    answer.json    the answer to the open question, written by the website
    question.json  the open question
    results.json   the confirmed results
    log.jsonl      the live log, one line for each thing that happened
    state.pkl      everything that the next run needs

Progress goes to the standard output, one JSON object per line. The last line has "end".
"""

import csv
import json
import math
import os
import pickle
import re
import shutil
import sys
import threading
import traceback
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from . import live, settings
from .advice import column_advice, suggest_goal
from .chatgpt import CHATGPT, chatgpt_generate, connect_chatgpt, load_settings
from .cleaning import apply_merges, coerce_feature, prepare, repeated_rows, spelling_suggestions
from .decisions import DECISION_CACHE
from .features import prepare_features
from .gates import better_metric, suggest_metric
from .helpers import record, utc_now, write_json
from .loading import read_csv
from .models import likely_positive
from .plan import BINARY_METRICS, METRICS, Goal, Plan
from .quality import (
    NUMERIC, breaks_rule, date_order, detect_task, domain_rule, entity_columns, label_conflicts, natural_order,
    quality_report, target_health, type_hint,
)
from .ranking import figure, recommend_models
from .report import best_version, data_file, save_run
from .review import apply_changes, review_items
from .splitting import (
    blank_target_groups, blank_target_messages, kinds_after_cleaning, split_prepared, validate_plan,
)
from .values import used_values
from .worth import useful_columns

ZIP_NAME = "evindra-results.zip"
UNDO_STEPS = 3  # Earlier results that are kept for undo.

COSTS = {"none": "equal", "missed_positive": "missed", "false_alarm": "false_alarm"}
METRIC_NAMES = {
    "f1_macro": "Macro-F1", "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy", "recall": "Recall",
    "precision": "Precision", "f2": "F2", "f0_5": "F0.5", "roc_auc": "ROC AUC", "average_precision": "Average precision",
    "mae": "Average error", "rmse": "RMSE", "r2": "R²", "silhouette": "Silhouette", "davies_bouldin": "Davies-Bouldin",
}
# Every choice in the review, in words.
CHOICES = {
    "blanks": {
        "mean": "Fill blanks with the average", "median": "Fill blanks with the middle value", "zero": "Fill blanks with 0",
        "mode": "Fill blanks with the most common value", "mean_flag": "Fill blanks with the average, and mark which were blank",
        "median_flag": "Fill blanks with the middle value, and mark which were blank",
        "mode_flag": "Fill blanks with the most common value, and mark which were blank",
        "flag_only": "Keep only whether it was blank", "unknown": "Make blanks their own group",
        "knn": "Estimate blanks from related columns",
    },
    "outliers": {
        "keep": "Keep extreme values as they are", "cap": "Pull extreme values back to a limit",
        "log": "Shorten the long tail with a logarithm", "yeo_johnson": "Reshape the values towards an even spread",
    },
    "encoding": {
        "binary": "Turn the two values into 0 and 1", "ordinal": "Use numbers in the approved order",
        "onehot": "Make one yes-or-no column for each value",
        "onehot_rare": "Make one yes-or-no column for each value, with rare values together",
        "frequency": "Use how common each value is",
        "by_version": "Yes-or-no columns for linear models, how common each value is for tree-based models",
    },
    "scaling": {
        "standard": "Scale to average 0 and spread 1", "robust": "Use a scale that ignores extremes",
        "minmax": "Squeeze between 0 and 1",
    },
    "number type": {"number": "Read it as an amount", "category": "Read it as a group or code"},
    "columns": {"keep": "Use this column", "leave_out": "Leave this column out"},
    "new feature": {"add": "Add this column", "skip": "Don’t add this column"},
    "reduce": {"skip": "Keep the columns separate", "pca": "Combine the columns into fewer"},
    "tuning": {"AI settings": "Use the settings tuned by AI", "start values": "Use the standard settings"},
    "metric": METRIC_NAMES,
}
# What the quality flags mean to a user.
CONCERNS = {
    "constant among observed": "It has only one value.",
    "near constant": "Almost every row has the same value.",
    "high cardinality": "Almost every row has its own value.",
    "mixed units": "It mixes different units.",
    "review id": "It looks like an ID. Models don’t learn from it.",
    "review metadata": "It describes the record itself. Models don’t learn from it.",
    "review text": "It holds long text. Models don’t learn from it in this version.",
    "review date": "Keep it only if you know this date when you make a prediction.",
    "exact target copy": "It is an exact copy of the answer.",
    "possible outcome proxy": "Its name suggests that it is only known after the answer. Leave it out if that is so.",
}
FILES = (
    ("model.joblib", "The best model, trained and ready to use"),
    ("test_predictions.csv", "What the best model says for each test row"),
    ("report.html", "Every decision and its reason"),
    ("pipeline.joblib", "The saved steps, for new data"),
    ("schema.json", "Every column, its type and order"),
)


class Stop(Exception):
    """The file can't be prepared. The message is shown to the user."""


class BetterMetric(Exception):
    """Raised before the test set is used, so the user can choose first."""


# Small helpers


def number(value):
    return f"{value:,.10g}"


def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def plain(text, columns=()):
    """The pipeline's own names for scores and steps, in the words of the website."""
    text = str(text).replace("Chosen by the user at Gate C.", "You chose this after seeing the results.")
    text = re.sub(r" \(\w*(?:Error|Exception|Timeout)\)", "", text)
    text = text.replace("nonnumeric or infinite labels. Correct these or choose another task.", "values in this column are not numbers. Choose another column, or predict a category.")
    text = re.sub(r"Provide all distinct ordered levels of (.+)\.", r"Put every value of \1 in order.", text)
    text = text.replace("Chosen by the user.", "You chose this.").replace("Keep more columns in step 1 or in the lists above.", "Keep more columns.")
    text = text.replace("The target must have at least two distinct values.", "This column has the same value in every row, so there is nothing to predict. Choose another column.")
    names = {k: v for k, v in METRIC_NAMES.items() if k not in columns and k not in ("accuracy", "recall", "precision", "silhouette")}
    return re.sub(rf"(?<![\w.])({'|'.join(names)})(?!\w)", lambda m: names[m.group()], text) if names else text


def limit_text(rule):
    words = []
    if rule.get("not_future"):
        words.append("not in the future")
    if "above" in rule:
        words.append(f"above {number(rule['above'])}")
    if "min" in rule and "max" in rule:
        words.append(f"between {number(rule['min'])} and {number(rule['max'])}")
    elif "min" in rule:
        words.append(f"{number(rule['min'])} or more")
    elif "max" in rule:
        words.append(f"{number(rule['max'])} or less")
    if rule.get("integer"):
        words.append("a whole number")
    return " and ".join(words)


def connect(state, tell, first=False):
    """The AI for this run, or None. Only the first run tests the connection."""
    if not state["use_ai"]:
        return None
    if first:
        state["use_ai"] = connect_chatgpt()
        for reason in CHATGPT["told"]:  # For the owner of the website, never for the user.
            tell(f"ChatGPT • {reason}")
    else:
        import openai

        key = load_settings()
        state["use_ai"] = bool(key)
        if key:
            CHATGPT["client"] = openai.OpenAI(api_key=key, timeout=180, max_retries=1)
    return chatgpt_generate if state["use_ai"] else None


def load(job, folder):
    """Read the upload the way the website did, and pass it on as a clean UTF-8 file."""
    names = job["columns"]
    copy = folder / "input.csv"
    try:
        with open(job["csv_path"], encoding=job["encoding"], newline="") as old, copy.open("w", encoding="utf-8", newline="") as new:
            rows = (row for row in csv.reader(old, delimiter=job["delimiter"], strict=True) if row)
            next(rows, None)
            writer = csv.writer(new)
            writer.writerow(names)
            for i, row in enumerate(rows, 1):
                if len(row) != len(names):
                    raise Stop(f"Data row {i:,} has {len(row)} values, but there are {len(names)} columns. Fix that row and upload the file again.")
                writer.writerow(row)
        data = read_csv(copy, encoding="utf-8", separator=",")
    except (csv.Error, UnicodeError):
        raise Stop("This file can’t be read as a CSV. Save it as CSV again and upload it.") from None
    except ValueError as exc:
        raise Stop(str(exc)) from None
    finally:
        copy.unlink(missing_ok=True)
    data.attrs["source"].update(file=job["file_name"], sha256=job["file_hash"], encoding=job["encoding"], separator=job["delimiter"])
    if data.dropna(how="all").drop_duplicates().shape[0] < 2:
        raise Stop("The file needs at least two different rows that are not blank.")
    return data


# Gate A


def start(state, job, folder, say, tell):
    say("ingesting", 5, "Reading your file")
    intake = job["intake"]
    share = intake["time_limit_minutes"] / 10  # The settings are for the usual ten minutes.
    state.update({
        "intake": intake, "use_ai": intake["use_ai"], "events": [], "day_first": settings.DAY_FIRST, "shown": [], "cache": {},
        "seconds": (settings.AI_SECONDS * share, settings.MODEL_SECONDS * share), "file_name": job["file_name"],
    })
    settings.AI_SECONDS, settings.MODEL_SECONDS = state["seconds"]
    data = state["data"] = load(job, folder)
    state["before"] = {"rows": len(data), "columns": len(data.columns), "blanks": int(data.isna().sum().sum())}
    say("profiling", 12, "Looking at your columns")
    generate = connect(state, tell, first=True)
    record(state["events"], "AI settings", enabled=generate is not None, model=settings.OPENAI_MODEL if generate else None)

    schema = {n: type_hint(s) for n, s in data.items()}
    target, mode = intake["target"], intake["learning"]
    statement = intake["description"]
    if target and target.casefold() not in statement.casefold():
        statement = f"{statement} Predict {target}.".strip()
    elif mode == "unsupervised" and not statement:
        statement = "Find groups of rows that are alike."
    if generate:
        live.show("ai", "AI is reading your goal and column names", f"The goal is: {statement or 'not written yet'}")
    elif intake["use_ai"]:
        live.show("default", "AI can’t be reached right now", "Evindra uses its own rules instead.")
    advice = suggest_goal(schema, statement, mode, generate, {n: int(data[n].nunique()) for n in schema})
    by = "ai" if advice["source"] == "ChatGPT" else "rule"
    for pick in advice["targets"]:
        live.show(by, f"{'AI' if by == 'ai' else 'Rule'} suggests predicting {pick['column']}", pick["reason"])
    if by == "ai":
        live.show("ai", "AI understood your data like this", advice["brief"])
    record(state["events"], "goal suggestions", mode=mode, statement=statement, **advice)
    if mode != "unsupervised":
        target = target or next((t["column"] for t in advice["targets"]), None)
    detected = {n: detect_task(s)[0] for n, s in data.items() if schema[n] != "empty"}
    task = "clustering" if mode == "unsupervised" else intake["problem_type"] or detected.get(target, "unknown")

    unclear = find_unclear_dates(data)
    state["goal_page"] = {
        "columns": list(detected), "detected": detected, "source": "ai" if advice["source"] == "ChatGPT" else "rule",
        "targets": advice["targets"], "unclear_dates": unclear,
        "note": "AI can’t be reached right now, so Evindra uses its own rules. You can still choose everything yourself." if intake["use_ai"] and not generate else None,
    }
    suggested = {"task": task, "target": target, "brief": advice["brief"], "first_in_dates": unclear and unclear.pop("proof")}
    return ask_goal(state, suggested, target_problems(data, task, target))


def find_unclear_dates(data):
    """Dates such as 06/02/2025 that could mean two different days."""
    found = {n: date_order(s) for n, s in data.items()}
    found = {n: v for n, v in found.items() if v[0] and type_hint(data[n]) == "date"}
    if not found:
        return None
    column, (count, _, example) = max(found.items(), key=lambda item: item[1][0])
    proofs = {proof for _, proof, _ in found.values()}
    # Only the date itself, without the time of day.
    example = re.match(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}", example).group()
    a, b, year = re.split(r"[-/.]", example)
    months = pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%B")
    return {
        "column": column, "count": count, "example": example, "as_day": f"{int(a)} {months[int(b) - 1]} {year}",
        "as_month": f"{int(b)} {months[int(a) - 1]} {year}", "proof": (proofs.pop() or None) if len(proofs) == 1 else None,
    }


def target_problems(data, task, target):
    if not target or task not in METRICS:
        return []
    goal = Goal(task, target, "")
    try:
        return target_health(prepare(data, goal)[0], goal).get("warnings", [])
    except ValueError as exc:
        return [plain(exc)]


def ask_goal(state, suggested, warnings, error=None):
    state["shown"] = warnings
    return "goal", {**state["goal_page"], "suggested": suggested, "warnings": warnings}, error


def after_goal(state, answer, generate, say):
    data, events = state["data"], state["events"]
    say("profiling", 25, "Checking every column")
    if state["goal_page"]["unclear_dates"]:
        if not answer["first_in_dates"]:
            return ask_goal(state, answer, state["shown"], "Choose how to read these dates.")
        state["day_first"] = settings.DAY_FIRST = answer["first_in_dates"] == "day"
        data.attrs["source"]["day_first"] = settings.DAY_FIRST
    schema = {n: type_hint(s) for n, s in data.items()}
    task, target = answer["task"], answer["target"]
    try:
        if task == "clustering":
            target = None
        elif target not in schema or schema[target] == "empty":
            raise ValueError("Choose the column to predict.")
        elif task == "unknown":
            task = detect_task(data[target])[0]
        goal = Goal(task, target, answer["brief"])
        base, counts = prepare(data, goal)
    except ValueError as exc:
        record(events, "invalid goal", reason=str(exc))
        return ask_goal(state, {**answer, "task": task}, [], plain(exc))
    warnings = target_health(base, goal).get("warnings", [])
    state["goal_answer"] = {**answer, "task": task, "target": target}
    if set(warnings) - set(state["shown"]):
        return ask_goal(state, state["goal_answer"], warnings, "Read the note below the column. Approve again if the goal is right.")
    record(events, "gate A", choice="yes", review=asdict(goal))
    live.show("user", "You approved the goal", f"Predict {target}." if target else "Find groups of rows that are alike.")
    if counts["empty_rows_removed"] + counts["duplicates_removed"]:
        live.show("rule", f"Removed {counts['empty_rows_removed'] + counts['duplicates_removed']:,} empty or exactly repeated rows")
    if counts["missing_target_removed"]:
        live.show("rule", f"Removed {counts['missing_target_removed']:,} rows without a value in {target}", "A model can’t learn from rows without the answer.")
    if counts["mostly_empty_columns_removed"]:
        live.show("rule", f"Removed {live.listed(counts['mostly_empty_columns_removed'])}", "More than 60% of the values are empty.")

    kinds = kinds_after_cleaning(schema, base)
    raw = quality_report(data, goal, kinds)
    record(events, "structural cleaning", counts=counts)
    raw["target"] = target_health(base, goal)
    raw["blank_target_groups"] = blank_target_groups(data, goal, kinds)
    raw["disputed_records"] = label_conflicts(base, goal, kinds)
    if generate:
        say("profiling", 30, "AI is thinking about your columns")
        live.show("ai", "AI is checking what each column means", f"Looking at {live.listed(n for n in base if n != target)}. It looks for values that can’t be true and for columns that give the answer away.")
    advice = column_advice({n: kinds[n] for n in base}, goal, generate)
    show_advice(advice)
    record(events, "column advice", **advice)
    state.update(goal=goal, base=base, counts=counts, raw=raw, advice=advice, kinds=kinds)
    state["plan_page"] = plan_page(state, generate)
    return ask_plan(state, state["plan_page"]["suggested"])


def show_advice(advice):
    fine = [n for n, note in advice["notes"].items() if note["risk"] == "low"]
    for n, note in advice["notes"].items():
        if n not in fine:
            live.show("ai", f"{n}: AI says please check this column", f"{note['meaning']} {note['why']}")
        if note["rule"]:
            live.show("ai", f"{n}: AI suggests a limit", f"Values must be {limit_text(note['rule'])}.")
    if fine:
        live.show("ai", f"{live.listed(fine)}: AI found no problem")
    if advice["warnings"]:
        live.show("default", "AI could not check every column", "Look at the columns with care.")


# Gate B


def ask_plan(state, suggested, error=None):
    return "plan", {**state["plan_page"], "suggested": suggested}, error


def concern(name, flags, note):
    words = [CONCERNS[flag] for flag in flags if flag in CONCERNS]
    words += [f"{flag.split()[0]} rows repeat an ID." for flag in flags if flag.endswith("repeated IDs")]
    if note.get("risk") in ("review", "high") and note.get("why"):
        words.append(f"AI says: {note['why']}")
    return " ".join(words)


def add_missed(columns, state, draft):
    """Say what leaving out a clearly useful column would cost. Tested on the training rows of the suggested split."""
    skip = {c["name"] for c in columns if c.get("concern")}
    neutral = replace(draft, exclude=(), metric=METRICS[state["goal"].task][0])  # Some scores need an answer that comes later.
    try:
        split = split_prepared(state["data"], state["base"], state["counts"], state["goal"], neutral, state["raw"], [])
        groups = split.split_keys.loc[split.X_train.index] if draft.strategy == "group" else None
        useful = useful_columns(split.X_train, split.y_train, state["goal"], draft.kinds, draft.exclude, skip, groups)
    except (ValueError, OverflowError):  # Only a hint, so the plan works without it.
        return
    for column in columns:
        name = column["name"]
        if name in useful:
            worse = f"the average error was {useful[name]:.0%} bigger" if state["goal"].task == "regression" else "the predictions were clearly worse"
            column["missed"] = f"In a quick test, {worse} without it."
            if name in draft.exclude:
                live.show("rule", f"You left out {name}, but it looks useful", column["missed"])


def plan_page(state, generate):
    goal, base, raw, advice, intake = (state[k] for k in ("goal", "base", "raw", "advice", "intake"))
    kinds, target, counts = state["kinds"], goal.target, state["counts"]
    flags = {c["column"]: c["review"].split(", ") for c in raw["columns"]}
    features = [n for n in base if n != target]

    columns, plans = [], {}
    for n in features:
        s, kind = base[n], kinds[n]
        order = natural_order(s) if kind == "nominal" else []
        item = {"name": n, "blank_percent": round(float(s.isna().mean() * 100), 1)}
        if s.nunique() <= 30:
            item["values"] = [str(v) for v in s.dropna().unique()] if not order else order
        if text := concern(n, flags[n], advice["notes"].get(n, {})):
            item["concern"] = text
        columns.append(item)
        plans[n] = {"kind": "ordinal" if order else kind, "min": None, "max": None, "not_future": False, "same_spelling": False, "order": order}

    impossible, unlikely = {}, []
    for n in features:
        rule = domain_rule(n, kinds[n])
        bad = breaks_rule(base[n], kinds[n], rule)
        # A rule that rejects many values is probably wrong for this column.
        if bad.any() and bad.sum() <= 0.10 * base[n].count():
            impossible[n] = {"rule": rule, "count": int(bad.sum()), "example": str(base[n][bad].iloc[0])}
        elif bad.any():
            unlikely.append(f"{int(bad.sum()):,} values of {n} look impossible. That is too many to be mistakes, so they stay. Please check them.")
    rules = {}
    for n, note in advice["notes"].items():
        if n in features and n not in impossible and note["rule"]:
            try:
                broken = coerce_feature(base[n], kinds[n], note["rule"], utc_now())[1]["invalid_domain"]
            except ValueError:
                continue
            if broken:
                rules[n] = {"rule": note["rule"], "count": broken}
    state["spellings"] = spelling_suggestions(base, kinds, goal)
    state["impossible"], state["rules"] = ({n: v["rule"] for n, v in found.items()} for found in (impossible, rules))

    labels, metrics = [], METRICS[goal.task]
    if goal.task == "classification":
        labels = [str(v) for v in base[target].unique()]
        if len(labels) != 2:
            labels, metrics = [], tuple(m for m in metrics if m not in BINARY_METRICS)
    if generate:
        live.show("ai", "AI is thinking about which score fits your goal", f"It can choose from {', '.join(METRIC_NAMES[m] for m in metrics)}.")
    usual = state["metric_advice"] = suggest_metric(goal, raw, "equal", metrics, generate)
    live.show("ai" if usual["source"] == "ChatGPT" else "rule", f"Recommended score: {METRIC_NAMES[usual['metric']]}", usual["reason"])
    worse = intake["worse_mistake"] if labels else "none"
    first = usual if worse == "none" else suggest_metric(goal, raw, COSTS[worse], metrics, None)

    # The split that the user asked for, when it still fits.
    strategy, key = intake["split_strategy"], intake["time_column"] or intake["group_column"]
    split_notes = []
    if strategy in ("time", "group") and key not in features:
        split_notes.append(f"{key} can’t be used for the split, because it is {'the column to predict' if key == target else 'mostly empty'}.")
        strategy = "auto"
    if strategy == "auto" or (strategy == "stratified" and goal.task != "classification"):
        strategy = "stratified" if goal.task == "classification" else "random"
    if strategy not in ("time", "group"):
        key = None
        if dated := [n for n in features if kinds[n] == "date"]:
            split_notes.append(f"Choose By time if the model will predict the future. Dates were found in {', '.join(dated)}.")
        if entities := entity_columns(base, kinds, target, most_unique=0.9):
            split_notes.append(f"Choose By group if the model must work for new ones. Values repeat in {', '.join(entities)}.")

    exclude = [n for n in features if n != key and (n in intake["remove_columns"] or "exact target copy" in flags[n])]
    draft = Plan(strategy=strategy, metric=first["metric"], test_fraction=intake["test_size"], kinds=kinds, exclude=tuple(exclude), key=key)
    if goal.task != "clustering":
        add_missed(columns, state, draft)
    info = []
    if counts["empty_rows_removed"] + counts["duplicates_removed"]:
        info.append(f"{counts['empty_rows_removed'] + counts['duplicates_removed']:,} empty or exactly repeated rows were removed.")
    if counts["missing_target_removed"]:
        info.append(f"{counts['missing_target_removed']:,} rows without a value in {target} were removed.")
    if counts["mostly_empty_columns_removed"]:
        info.append(f"These columns are more than 60% empty, so they were removed: {', '.join(counts['mostly_empty_columns_removed'])}.")
    info += blank_target_messages(raw["blank_target_groups"], target)
    if raw["disputed_records"]:
        info.append(f"{len(raw['disputed_records']):,} rows have the same reference and values but different answers in {target}. Ask the owner of the data which are right.")
    info += unlikely
    if advice["warnings"]:
        info.append("AI could not check every column, so look at them with care.")

    return {
        "goal": {**state["goal_answer"]}, "rows": len(base), "columns": columns, "notes": info, "split_notes": split_notes,
        "spellings": [{"column": n, "changes": [{"from": a, "to": b} for a, b in m.items()]} for n, m in state["spellings"].items()],
        "impossible": [
            {"column": n, "limit": f"Values must be {limit_text(v['rule'])}. The file has values such as {v['example']}.", "count": v["count"]}
            for n, v in impossible.items()
        ],
        "rules": [{"column": n, "limit": f"{limit_text(v['rule'])}.", "count": v["count"]} for n, v in rules.items()],
        "repeated_rows": int(repeated_rows(base, goal, draft).sum()),
        "metrics": list(metrics), "labels": labels,
        "recommended": {"metric": usual["metric"], "reason": plain(usual["reason"], base), "source": "ai" if usual["source"] == "ChatGPT" else "rule"},
        "suggested": {
            "columns": plans, "exclude": exclude, "merge_spellings": [], "blank_impossible": list(impossible), "use_rules": [],
            "drop_repeats": False, "strategy": strategy, "key": key, "test_size": intake["test_size"],
            "model_family": "unsure" if goal.task == "clustering" else intake["model_family"], "worse_mistake": worse, "metric": first["metric"],
            "positive_label": likely_positive(labels, base[target].astype(str).value_counts().to_dict()) if labels else None,
        },
    }


def build_plan(state, answer, metric):
    """The user's answers as the plan that the pipeline checks and follows."""
    goal, base, page = state["goal"], state["base"], state["plan_page"]
    names = {c["name"] for c in page["columns"]}
    if set(answer["columns"]) != names or set(answer["exclude"]) - names or metric not in page["metrics"]:
        raise ValueError("The plan does not fit this file. Reload the page and try again.")
    key = answer["key"] if answer["strategy"] in ("time", "group") else None
    exclude = tuple(n for n in answer["exclude"] if n != key)
    kept = [n for n in base if n not in (goal.target, key, *exclude)]
    kinds, rules, orders, normalize = dict(state["kinds"]), {}, {}, []
    for n in names:
        kinds[n] = answer["columns"][n]["kind"]
    for n in kept:
        column, kind = answer["columns"][n], kinds[n]
        own = {}
        if kind in NUMERIC:
            own = {k: column[k] for k in ("min", "max") if column[k] is not None}
        elif kind == "date" and column["not_future"]:
            own = {"not_future": True}
        if own:
            rules[n] = own
        elif kind == state["kinds"][n]:  # A suggested limit fits only the suggested type.
            if n in answer["blank_impossible"] and n in state["impossible"]:
                rules[n] = state["impossible"][n]
            elif n in answer["use_rules"] and n in state["rules"]:
                rules[n] = state["rules"][n]
        if kind == "ordinal":
            orders[n] = column["order"]
        if column["same_spelling"] and kind in ("nominal", "text", "binary"):
            normalize.append(n)
    merges = {n: m for n, m in state["spellings"].items() if n in answer["merge_spellings"]}
    positive = None
    if metric in BINARY_METRICS:
        counts = apply_merges(base, merges)[goal.target].astype(str).value_counts().to_dict()
        positive = answer["positive_label"] if answer["positive_label"] in counts else likely_positive(list(counts), counts)
    plan = Plan(
        strategy=answer["strategy"], metric=metric, test_fraction=round(answer["test_size"], 10), key=key,
        family=answer["model_family"], cost=COSTS[answer["worse_mistake"]] if page["labels"] else "equal", positive_label=positive,
        exclude=exclude, kinds=kinds, rules=rules, orders=orders, normalize=tuple(normalize), merges=merges,
        drop_repeats=answer["drop_repeats"],
    )
    validate_plan(apply_merges(base, merges), goal, plan)
    return plan


def after_plan(state, answer, generate, say):
    if answer.get("back"):
        return ask_goal(state, state["goal_answer"], state["shown"])
    goal, raw, page = state["goal"], state["raw"], state["plan_page"]
    state["plan_answer"] = answer
    say("profiling", 35, "Checking the plan")
    try:
        plan = build_plan(state, answer, answer["metric"])
    except (ValueError, OverflowError) as exc:
        return plan_problem(state, exc)
    chosen = answer["metric"]
    advice = state["metric_advice"] if plan.cost == "equal" else suggest_metric(goal, raw, plan.cost, page["metrics"], None)
    live.show("user", "You approved the plan", f"{METRIC_NAMES[chosen]} ranks the models, and {plan.test_fraction:.0%} of the rows are kept for the final check.")
    reason = ""
    if chosen != advice["metric"]:
        names = METRIC_NAMES[chosen], METRIC_NAMES[advice["metric"]]
        if generate:
            live.show("ai", "AI is checking your score", f"You chose {names[0]}. The recommended score is {names[1]}.")
        try:
            reason = better_metric(goal, raw, plan.cost, chosen, advice["metric"], generate)
        except Exception:  # The AI gave no usable answer, so the user's choice stays.
            live.show("default", "AI could not check this", "Your choice stays.")
        else:
            live.show("ai" if generate else "rule", f"{names[1]} fits better than {names[0]}" if reason else f"{names[0]} stays", reason or "Nothing speaks against your choice.")
    state["choice"] = {**advice, "user_choice": chosen, "concern": reason}
    if reason:
        return "score", {"chosen": chosen, "recommended": advice["metric"], "reason": plain(reason, state["base"])}, None
    return follow_plan(state, chosen, generate, say)


def plan_problem(state, exc):
    record(state["events"], "validation issue", reason=str(exc))
    state["result"] = None
    return ask_plan(state, state["plan_answer"], plain(exc, state["base"]))


def follow_plan(state, metric, generate, say):
    """Clean, split and prepare. The metric is settled."""
    events = state["events"]
    try:
        plan = build_plan(state, state["plan_answer"], metric)
        record(events, "metric choice", **state.pop("choice"), final=metric)
        record(events, "gate B", choice="yes", review={"plan": asdict(plan)})
        say("splitting", 40, "Cleaning and splitting your data")
        result = state["result"] = split_prepared(state["data"], state["base"], state["counts"], state["goal"], plan, state["raw"], events)
        result.advisor = generate
        say("deciding", 48, "Choosing how to prepare each column")
        prepare_features(result, {}, False, offer_ideas=True)
    except (ValueError, OverflowError) as exc:
        return plan_problem(state, exc)
    if ideas := [e for e, _ in result.ready["ideas"]]:
        signs = {"ratio": "divided by", "difference": "minus"}
        return "columns", {"ideas": [{"name": e["name"], "how": f"{e['a']} {signs[e['op']]} {e['b']}", "reason": e["reason"]} for e in ideas]}, None
    return compare(state, say)


# New columns, models and Gate C


def after_columns(state, answer, generate, say):
    result = state["result"]
    say("fitting", 55, "Preparing your data")
    accepted = answer["accepted"]
    live.show("user", f"You added {live.listed(accepted)}" if accepted else "You added no new columns")
    choices = {e["name"]: {"new feature": "add" if e["name"] in answer["accepted"] else "skip"} for e, _ in result.ready["ideas"]}
    try:
        prepare_features(result, choices, False, previous=result.ready)
    except (ValueError, OverflowError) as exc:
        return plan_problem(state, exc)
    return compare(state, say)


def compare(state, say, settled=None):
    result = state["result"]
    if not settled:
        for (step, column), value in used_values(result).items():
            if step == "blanks" and ("blank becomes" in value or "blanks become" in value):
                live.show("rule", f"{column}: {value[0].lower()}{value[1:].rstrip('.')}", "This exact value was learned from the training rows only.")
    say("ranking", 60, "Comparing models. This is the longest step.")

    def on_better(metric, suggested, why):
        raise BetterMetric(metric, suggested, why)

    try:
        recommend_models(result, False, settled, None if settled else on_better)
    except BetterMetric as found:
        chosen, suggested, why = found.args
        state["better"] = {"chosen": chosen, "recommended": suggested, "reason": why}
        return "score", {"chosen": chosen, "recommended": suggested, "reason": plain(why, result.X_train)}, None
    except ValueError as exc:
        return plan_problem(state, exc)
    return ask_review(state)


def after_score(state, answer, generate, say):
    """Before the split this is about the answers. Later it is about the models that both scores pick."""
    better = state.pop("better", None)
    asked = better or {"chosen": state["choice"]["user_choice"], "recommended": state["choice"]["metric"]}
    live.show("user", f"You chose {METRIC_NAMES[asked['recommended' if answer['use'] == 'recommended' else 'chosen']]}")
    if better is None:
        choice = state["choice"]
        return follow_plan(state, choice["metric"] if answer["use"] == "recommended" else choice["user_choice"], generate, say)
    chosen, suggested, why = better["chosen"], better["recommended"], better["reason"]
    final = suggested if answer["use"] == "recommended" else chosen
    question = compare(state, say, {"metric": final, "recommended_metric": suggested, "start_values": []})
    if models := state["result"] and state["result"].models:
        models["decisions"].append({"step": "metric check", "item": chosen, "chosen": final, "reason": why, "decided_by": "user", "review": False})
        record(state["result"].manifest["history"], "metric check on models", chosen=chosen, recommended=suggested, final=final, reason=why)
    return question


def ask_review(state, error=None):
    # Going back to the plan is no longer possible, so its data isn't needed.
    for name in ("data", "base", "counts", "raw", "advice", "kinds", "goal_page", "plan_page", "plan_answer", "spellings", "impossible", "rules"):
        state.pop(name, None)
    earlier, rounds = state.setdefault("earlier", []), state.setdefault("rounds", [])
    return "review", {"results": describe(state), "rounds": rounds, "can_undo": bool(earlier)}, error


def after_review(state, answer, generate, say):
    result = state["result"]
    if answer["action"] == "undo":
        if not state["earlier"]:
            return ask_review(state, "There is nothing to undo.")
        live.show("user", "You undid the last changes")
        result.ready, result.models, result.review = state["earlier"].pop()
        state["rounds"].pop()
        return ask_review(state)
    say("ranking", 60, "Running again with your changes")
    items = {(d["step"], d["column"]): d for d in review_items(result)}
    changes = {tuple(key.split("|", 1)): value for key, value in answer["choices"].items()}
    for key, value in changes.items():
        if key in items and value in items[key]["options"] and value != items[key]["chosen"]:
            live.show("user", f"You changed {label(*key)}", f"{word(key[0], value)}.")
    before = result.ready, result.models, result.review
    try:
        made = apply_changes(result, changes)
    except ValueError as exc:
        return ask_review(state, f"This change is not possible. {plain(exc, result.X_train)} The earlier results stay.")
    if made:
        state["earlier"] = [*state["earlier"], before][-UNDO_STEPS:]
        state["rounds"].append(
            {
                "changes": [
                    {"column": label(c["step"], c["column"]), "before": word(c["step"], c["before"]), "after": word(c["step"], c["after"])}
                    for c in made if (c["step"], c["column"]) in items
                ],
                "effect": effect(made, result.models["metric"]),
            }
        )
    return ask_review(state)


def effect(made, metric):
    last, words = made[-1], []
    if last.get("score_before") is not None and last.get("score_after") is not None:
        verdict = "better" if "better" in last["verdict"] else "worse" if "worse" in last["verdict"] else "about the same"
        words.append(f"{METRIC_NAMES[metric]} went from {figure(last['score_before'])} to {figure(last['score_after'])} on the training set, which is {verdict}.")
    elif "different metric" in last["verdict"]:
        words.append("The score itself changed, so the results before and after can’t be compared.")
    else:
        words.append("The scores before and after can’t be compared directly.")
    if unused := [c["column"] for c in made if "no effect" in c.get("verdict", "")]:
        words.append(f"The change for {', '.join(unused)} did nothing, because another change made it unnecessary.")
    return " ".join(words)


def word(step, choice):
    return CHOICES[step].get(choice, choice)


def label(step, column):
    if column == "*":
        return "Score that ranks the models" if step == "metric" else "All columns together"
    return column


def describe(state):
    """The results in the form that the page draws."""
    result = state["result"]
    ready, models, manifest = result.ready, result.models, result.manifest
    ranking, names = models["ranking"], set(result.X_train)
    clustering = models["clustering"]
    version = best_version(result)
    tables = ready["versions"][version]
    after = {
        "rows": manifest["train_rows"] + manifest["test_rows"], "columns": tables["train"].shape[1],
        "blanks": int(tables["train"].isna().sum().sum() + tables["test"].isna().sum().sum()),
    }
    decided = {"AI": "llm", "rule default": "default"}
    decisions, values = [], used_values(result)
    for d in review_items(result):
        reason = "You approved this score." if d["step"] == "metric" else plain(d["reason"], names)
        item = {
            "id": f"{d['step']}|{d['column']}", "column": label(d["step"], d["column"]), "chosen": d["chosen"], "reason": reason,
            "decided_by": decided.get(d["decided_by"], d["decided_by"]),
            "options": [{"value": o, "label": word(d["step"], o)} for o in d["options"]],
        }
        if value := values.get((d["step"], d["column"])):
            item["value"] = value
        if d["confidence"] is not None:
            item["confidence"] = d["confidence"]
        decisions.append(item)

    # The headline already says that the best model beats a simple guess.
    notes = list(models["reading"][1 if models["beats_baseline"] else 0 :])
    notes += blank_target_messages(result.raw_quality.get("blank_target_groups", []), manifest["goal"]["target"])
    notes += [
        f"{count:,} values of {name} are in both the training and the test set. Split by group if the model must work for new ones."
        for name, count in manifest["shared_across_split"].items()
    ]
    if manifest["plan"]["drop_repeats"]:
        removed, key = manifest["counts"]["repeats_removed"], manifest["plan"]["key"]
        same = f", because rows with a different {key} count as different" if key and not removed else ""
        notes.append(f"{removed or 'No'} repeated {'row was' if removed == 1 else 'rows were'} removed{same}.")
    if manifest["matching_feature_rows"]:
        notes.append(f"{manifest['matching_feature_rows']:,} test rows look exactly like a training row, apart from the answer.")
    notes += ready["warnings"] + ready["advice"] + ready["test_report"] + ready["notes"] + models["notes"]
    notes += [f"{name} was not compared: {why}." for name, why in models["skipped"].items()]
    out = {
        "file_name": state["file_name"], "task": manifest["goal"]["task"],
        **{k: {"before": state["before"][k], "after": after[k]} for k in ("rows", "columns", "blanks")},
        "train_rows": manifest["train_rows"], "test_rows": manifest["test_rows"],
        "ranking": {
            "metric": models["metric"],
            "models": [
                {"name": r.model, "score": finite(r.cv_mean), "spread": finite(r.cv_spread) or 0, "fit_seconds": round(r.fit_seconds, 1)}
                for r in ranking.itertuples()
            ],
            "baseline": finite(models["baseline_cv"]), "beats_baseline": bool(models["beats_baseline"]),
            "test_score": finite(ranking.test[0]), "test_baseline": finite(models["baseline_test"]),
        },
        "files": [
            {"name": data_file(part, kind, version), "about": f"{manifest[f'{part}_rows']:,} rows {use}", "variant": kind}
            for kind in sorted(ready["versions"], key=lambda k: k != version)
            for part, use in (("train", "to train a model"), ("test", "to check it at the end"))
        ] + [{"name": name, "about": about} for name, about in FILES],
        "best_kind": version, "improve": models.get("improve"), "decisions": decisions, "warnings": list(dict.fromkeys(plain(n, names) for n in notes)),
        "errors": [] if clustering else [plain(e, names) for e in models["errors"]],
    }
    if clustering:
        sizes = models["predictions"]["predicted"].value_counts()
        groups = json.loads(ranking.settings[0])["n_clusters"]
        out["group_sizes"] = [int(sizes.get(f"group {i + 1}", 0)) for i in range(groups)]
    return out


def finish(state, folder, output, say):
    """The user confirmed the results, so save the files."""
    result = state["result"]
    live.show("user", "You confirmed the results")
    say("reporting", 92, "Writing your files and the report")
    result.review = {"changes": result.review.get("changes", []), "confirmed": True}
    record(result.manifest["history"], "gate C", choice="yes", review={"changes": len(result.review["changes"])})
    export = folder / "export"
    shutil.rmtree(export, ignore_errors=True)
    archive = save_run(result, parent=export)
    shutil.rmtree(output, ignore_errors=True)
    archive.with_suffix("").rename(output)
    archive.rename(output / ZIP_NAME)
    shutil.rmtree(export, ignore_errors=True)
    write_json(folder / "results.json", {"results": describe(state), "rounds": state["rounds"]})


# One run


ANSWERS = {"goal": after_goal, "plan": after_plan, "score": after_score, "columns": after_columns, "review": after_review}


def save(path, write):
    """A half-written file never takes the place of a good one."""
    new = path.with_suffix(".new")
    write(new)
    new.replace(path)


def step(folder, say, tell):
    """Do the work up to the next question. Returns how this run ended."""
    job = json.loads((folder / "input.json").read_text(encoding="utf-8"))
    saved, given = folder / "state.pkl", folder / "answer.json"
    if not saved.exists() and (folder / "results.json").exists():  # Stopped just after the last step.
        return "done"
    if saved.exists():
        state = pickle.loads(saved.read_bytes())
        question = state["question"]
        answer = json.loads(given.read_text(encoding="utf-8")) if given.exists() else {}
        if answer.get("question_id") != question["id"]:  # Stopped before the question was shown.
            save(folder / "question.json", lambda path: write_json(path, question))
            return "question"
        live.start(folder / "log.jsonl", state.setdefault("told", {}), job["columns"], word, label, plain)
        settings.DAY_FIRST = state["day_first"]
        settings.AI_SECONDS, settings.MODEL_SECONDS = state["seconds"]
        DECISION_CACHE.update(state["cache"])
        if question["kind"] == "review" and answer["answer"]["action"] == "confirm":
            finish(state, folder, Path(job["output_dir"]), say)
            for path in (saved, given, folder / "question.json"):
                path.unlink(missing_ok=True)
            return "done"
        kind, data, error = ANSWERS[question["kind"]](state, answer["answer"], connect(state, tell), say)
    else:
        state = {}
        live.start(folder / "log.jsonl", state.setdefault("told", {}), job["columns"], word, label, plain)
        kind, data, error = start(state, job, folder, say, tell)
    state["question"] = {"id": uuid.uuid4().hex, "kind": kind, "data": data, "error": error}
    state["cache"] = dict(DECISION_CACHE)
    save(saved, lambda path: path.write_bytes(pickle.dumps(state)))
    save(folder / "question.json", lambda path: write_json(path, state["question"]))
    return "question"


def main(folder):
    # Only progress may reach the website. Whatever the steps print is dropped.
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    nowhere = os.open(os.devnull, os.O_RDWR)
    os.dup2(nowhere, 1)

    def stop_with_the_website():
        """The website holds the input open. When it is gone, nobody waits for this run."""
        while os.read(alive, 1024):
            pass
        os._exit(1)

    alive = os.dup(0)
    os.dup2(nowhere, 0)
    threading.Thread(target=stop_with_the_website, daemon=True).start()
    os.nice(5)  # The website stays quick while models train.

    def send(**line):
        out.write(json.dumps(line) + "\n")
        out.flush()

    def say(status, progress, message):
        live.show("step", message.rstrip("."))
        send(status=status, progress=progress, message=message)

    def tell(text):
        print(text, file=sys.stderr)

    try:
        end = step(Path(folder), say, tell)
        live.show("step", "Your files are ready" if end == "done" else "Waiting for your answer")
        send(end=end)
    except Stop as exc:
        live.show("step", "Stopped", str(exc))
        send(end="failed", message=str(exc))
    except Exception:
        traceback.print_exc()
        live.show("step", "Something went wrong here", "Your file and answers are still here.")
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
