"""Gate A (goal) and Gate B (data), then the split."""

import csv
from dataclasses import asdict

from . import settings
from .advice import clean_rule, column_advice, show_notes, suggest_goal
from .chatgpt import ai_object, connect_chatgpt
from .cleaning import (
    apply_merges, coerce_feature, prepare, repeated_rows, spelling_suggestions, transform_features,
)
from .helpers import record, short, utc_now
from .loading import load_user_data
from .models import likely_positive
from .plan import BINARY_METRICS, Goal, METRICS, Plan
from .prompts import Cancelled, ask, fraction, gate, menu_columns, select_many, select_one
from .quality import (
    KINDS, NUMERIC, breaks_rule, date_order, detect_task, domain_rule, entity_columns, label_conflicts,
    natural_order, quality_report, show_quality, target_health, type_hint,
)
from .splitting import (
    blank_target_groups, blank_target_messages, kinds_after_cleaning, split_prepared, validate_plan,
)


def choose_goal(data, schema, generate, events):
    mode = ask("Learning type", "unknown", ("supervised", "unsupervised", "unknown"))
    statement = ask(
        "What should the analysis predict or discover? Include relevant units or constraints if known"
    )
    unique = {n: int(data[n].nunique()) for n in schema}
    while True:
        suggestions = suggest_goal(schema, statement, mode, generate, unique)
        record(events, "goal suggestions", mode=mode, statement=statement, **suggestions)
        print("\n" + suggestions["source"], "•", suggestions["brief"])
        for item in suggestions["targets"]:
            print("Possible target", item["column"], "—", item["reason"])
        brief = ask("Edit brief or press Enter to keep") or suggestions["brief"]
        while True:
            if mode == "unsupervised":
                task = "clustering"
            else:
                choices = ("classification", "regression") + (
                    ("clustering",) if mode == "unknown" else ()
                )
                task = ask("Task • unknown lets the system detect it", "unknown", (*choices, "unknown"))
            target = None if task == "clustering" else select_one(data, "Target column")
            if task == "unknown":
                task, why = detect_task(data[target])
                print(f"Detected task • {task} • {target} has {why}")
            goal = Goal(task, target, brief)
            print(f"\n{task} • target {target if target else 'none'} • {brief}")
            if gate("A", events, asdict(goal)) == "edit":
                mode = ask("Learning type", mode, ("supervised", "unsupervised", "unknown"))
                statement = ask("Revised objective or Enter to keep") or statement
                break
            try:
                base, counts = prepare(data, goal)
                warnings = target_health(base, goal).get("warnings", [])
                for message in warnings:
                    print("Check the target.", message)
                if warnings and ask("Continue with this goal?", "yes", ("yes", "no")) == "no":
                    continue
                return goal, base, counts
            except ValueError as exc:
                record(events, "invalid goal", reason=str(exc))
                print(exc, "Choose again or enter :q to stop.")
                if mode == "unsupervised":
                    raise Cancelled


def edit_features(base, kept, kinds):
    corrections = {}
    ordered = {}
    normalize = []
    while True:
        col = select_one(
            base, "Edit a feature type or add a rule • Enter to finish", set(base) - kept, True
        )
        if col is None:
            break
        kind = ask("Type for " + col, kinds[col], KINDS[:-1])
        rule = {}
        if kind in NUMERIC:
            for key in ("min", "max"):
                value = ask(f"Inclusive {key} • Enter for no bound")
                if value:
                    rule[key] = float(value)
        if kind == "date" and ask("Mark future values missing?", "no", ("yes", "no")) == "yes":
            rule = {"not_future": True}
        if kind == "ordinal":
            print("Observed values", base[col].dropna().unique()[:30].tolist())
            line = ask(
                "Ordered values, lowest first, separated by commas. Quote values containing commas"
            )
            if not line:
                raise ValueError("Ordinal fields need an explicit order.")
            ordered[col] = [
                x.strip() for x in next(csv.reader([line], skipinitialspace=True, strict=True))
            ]
        else:
            ordered.pop(col, None)
        if col in normalize:
            normalize.remove(col)
        if (
            kind in {"nominal", "text", "binary"}
            and ask("Unify letter case and spaces?", "no", ("yes", "no")) == "yes"
        ):
            normalize.append(col)
        kinds[col] = kind
        corrections[col] = clean_rule(rule, kind)
    return corrections, ordered, tuple(normalize)


def choose_merges(base, kinds, goal):
    found = spelling_suggestions(base, kinds, goal)
    if not found:
        return {}
    print("\nPossible spelling variants • merged only if you accept")
    for name, mapping in found.items():
        print(" ", name, ", ".join(f"{a} → {b}" for a, b in mapping.items()))
    accept = ask("Merge these spellings", "none", ("none", "select", "all"))
    if accept == "none":
        return {}
    if accept == "all":
        return found
    return {n: found[n] for n in select_many(base, "Columns whose spellings to merge", found)}


def metric_issue(metric, cost, health):
    """Return a clear mismatch between a metric and the confirmed goal, or an empty string."""
    if cost == "missed" and metric in ("precision", "f0_5", "accuracy"):
        return f"You said missed cases cost more, but {metric} does not focus on them."
    if cost == "false_alarm" and metric in ("recall", "f2", "accuracy"):
        return f"You said false alarms cost more, but {metric} does not focus on them."
    if metric == "accuracy" and health.get("imbalance_ratio", 1) >= 4:
        return (
            f"One class has {health['majority_pct']}% of the rows. "
            "Always guessing that class would already look accurate."
        )
    return ""


def metric_facts(goal, raw, cost):
    """Facts for the AI. Contains no target values or class names."""
    health = raw["target"]
    facts = {"problem": goal.brief, "task": goal.task, "target": goal.target}
    if goal.task == "classification":
        counts = sorted(health["class_counts"].values(), reverse=True)
        facts["classes"] = len(counts)
        facts["class_percentages"] = [round(100 * c / sum(counts), 1) for c in counts[:20]]
        facts["costlier_error"] = {
            "missed": "missed positive cases", "false_alarm": "false alarms"
        }.get(cost, "both equal or not stated")
    elif goal.task == "regression":
        column = next(c for c in raw["columns"] if c["column"] == goal.target)
        facts["target_skew"] = column["skew"]
        facts["target_outlier_rows"] = column["iqr_outliers"]
        facts["rows"] = raw["rows"]
    return facts


def suggest_metric(goal, raw, cost, options, generate):
    """Recommend one metric. Fixed rules take over when the AI is off or its answer does not fit."""
    health = raw["target"]
    if cost in ("missed", "false_alarm"):
        default = "f2" if cost == "missed" else "precision"
    elif goal.task == "classification" and len(health["class_counts"]) == 2:
        default = "average_precision" if health["imbalance_ratio"] >= 2 else "roc_auc"
    elif goal.task == "regression":
        column = next(c for c in raw["columns"] if c["column"] == goal.target)
        default = "mae" if abs(column["skew"] or 0) > 1 or (column["iqr_outliers"] or 0) > 0.01 * raw["rows"] else "rmse"
    else:
        default = options[0]
    reason = {
        "f2": "It gives missed cases more weight.",
        "precision": "It counts how many of the reported cases are real, so false alarms cost the most.",
        "average_precision": "It judges how well the rarer class is found when the classes are uneven.",
        "roc_auc": "It judges how well the two classes are separated when they are fairly even.",
        "rmse": "It punishes large errors more, which is safe when there are few extreme values.",
        "f1_macro": "It treats every class as equally important.",
        "mae": "It is the average error in the target's own unit, and extreme values do not dominate it.",
        "silhouette": "It measures how well separated the groups are.",
    }[default]
    source = "Rule from your answer" if cost in ("missed", "false_alarm") else "Local rules"
    # The AI suggests a metric only when the user did not say which error costs more.
    if generate and cost == "equal":
        try:
            out = ai_object(
                generate,
                "Recommend the one evaluation metric that best fits this problem. Consider the problem, "
                "the costlier error and the balance or skew of the target. Use an allowed name exactly. "
                'Return {"metric":"...","reason":"one short sentence in simple words"}.',
                {**metric_facts(goal, raw, cost), "allowed": list(options)},
            )
            pick, why = out.get("metric"), short(out.get("reason"))
            if pick not in options or not why:
                raise ValueError("Invalid metric")
            if not metric_issue(pick, cost, raw["target"]):
                return {"metric": pick, "reason": why, "source": "ChatGPT"}
            source = "Local rules • the AI suggestion did not fit your answers"
        except Exception as exc:
            source = "Local rules • AI response unavailable (" + type(exc).__name__ + ")"
    return {"metric": default, "reason": reason, "source": source}


def better_metric(goal, raw, cost, chosen, suggested, generate):
    """Explain why the suggestion fits better than the user's choice, or return an empty string."""
    issue = metric_issue(chosen, cost, raw["target"])
    if issue or not generate:
        return issue
    # The names are sorted and unlabelled, so the AI does not know which one it suggested.
    out = ai_object(
        generate,
        "Check which of these two evaluation metrics fits the problem. Judge the fit only, because "
        'scores of different metrics cannot be compared. Answer "both" when both are suitable, and '
        "name one only when the other would mislead the user. "
        'Return {"better":"exact name or both","reason":"one short sentence in simple words"}.',
        {**metric_facts(goal, raw, cost), "metrics": sorted((chosen, suggested))},
    )
    if out.get("better") not in (chosen, suggested, "both"):
        raise ValueError("Invalid comparison")
    if out["better"] != suggested:
        return ""
    return short(out.get("reason")) or "It matches your goal more closely."


def choose_metric(goal, raw, cost, options, generate, events):
    """Recommend, let the user choose, and speak up only when the recommendation fits better."""
    advice = suggest_metric(goal, raw, cost, options, generate)
    suggested = advice["metric"]
    print(f"\nRecommended metric • {suggested} • {advice['reason']} ({advice['source']})")
    chosen = final = ask("Evaluation metric • Enter accepts the recommendation", suggested, options)
    reason = ""
    if chosen != suggested:
        try:
            reason = better_metric(goal, raw, cost, chosen, suggested, generate)
            if not reason:
                note = "also suits this goal" if generate else "has no conflict with your answers"
                print(f"Checked • {chosen} {note}. Your choice stays.")
        except Exception as exc:
            print("The AI could not compare the two metrics. Your choice stays.", type(exc).__name__)
        if reason:
            print(f"Your choice {chosen} is not the best fit here. {suggested} fits better • {reason}")
            answer = ask(
                f"Use my recommendation {suggested}, or keep your choice {chosen}?",
                options=("recommended", "keep"),
            )
            final = suggested if answer == "recommended" else chosen
    record(events, "metric choice", **advice, user_choice=chosen, concern=reason, final=final)
    return final


def choose_plan(base, goal, raw, advice, generate, events):
    cls = goal.task == "classification"
    kinds = {c["column"]: c["kind"] for c in raw["columns"]}
    merges = choose_merges(base, kinds, goal)
    base = apply_merges(base, merges)
    dated = [n for n in base if kinds[n] == "date"]
    if dated:
        print("Dates found in", dated, "• choose time if the model will predict the future")
    entities = entity_columns(base, kinds, goal.target, most_unique=0.9)
    if entities:
        print("Repeated references in", entities, "• choose group to keep each one on a single side")
    methods = ("random", "time", "group")
    method = ask(
        "Split", "stratified" if cls else "random", ("stratified", *methods) if cls else methods
    )
    key = None
    if method in ("time", "group"):
        key = select_one(
            base, method.title() + " column • automatically held out of features", (goal.target,)
        )
        print("Entire groups or equal timestamps stay together. The realized row ratio can differ.")
    frac = fraction(ask("Train/test ratio", "80/20"))
    family = (
        "unsure"
        if goal.task == "clustering"
        else ask("Model family", "unsure", ("linear", "tree", "unsure"))
    )
    metrics = METRICS[goal.task]
    cost = "equal"
    positive = None
    if cls:
        if base[goal.target].nunique() == 2:
            cost = ask("More costly error", "equal", ("missed", "false_alarm", "equal"))
        else:
            metrics = tuple(m for m in metrics if m not in BINARY_METRICS)
    metric = choose_metric(goal, raw, cost, metrics, generate, events)
    if metric in BINARY_METRICS:
        labels = list(base[goal.target].unique())
        print("Labels", labels)
        usual = likely_positive(labels, base[goal.target].value_counts().to_dict())
        while positive not in labels:
            positive = ask("Exact positive label, the answer you want to find • Enter accepts", usual)
    candidates = set(base.columns) - {goal.target, key}
    flagged = [
        c["column"]
        for c in raw["columns"]
        if c["column"] in candidates
        and (c["review"] or advice["notes"].get(c["column"], {}).get("risk") in ("review", "high"))
    ]
    print("Review before keeping", flagged or "no flagged columns")
    print("Also exclude any column whose value you would not know yet at the moment of prediction.")
    excluded = select_many(base, "Exclude features • Enter keeps all eligible columns", candidates)
    kept = candidates - set(excluded)
    if not kept:
        raise ValueError("At least one feature is required.")
    edits, orders, normal = edit_features(base, kept, kinds)
    found = {n: natural_order(base[n]) for n in base if n in kept and n not in edits and kinds[n] == "nominal"}
    found = {n: order for n, order in found.items() if order}
    if found:
        print("\nThese categories look ordered")
        for n, order in found.items():
            print(" ", n, "•", " < ".join(order))
        if ask("Use these orders?", "yes", ("yes", "no")) == "yes":
            orders.update(found)
            kinds.update(dict.fromkeys(found, "ordinal"))
    standard = {}
    for n in base:
        rule = domain_rule(n, kinds[n]) if n in kept and n not in edits else {}
        broken = int(breaks_rule(base[n], kinds[n], rule).sum()) if rule else 0
        # A rule that rejects many values is probably wrong for this column.
        if broken and broken <= 0.10 * base[n].count():
            standard[n] = rule
            limits = "must be above 0" if "above" in rule else rule
            print("  Impossible values •", n, limits, "•", broken, "would become missing")
        elif broken:
            print("  Many values look impossible •", n, "•", broken, "• left unchanged, please check")
    if standard and ask("Mark these impossible values as missing?", "yes", ("yes", "no")) == "no":
        standard = {}
    suggested = {
        n: v["rule"]
        for n, v in advice["notes"].items()
        if n in kept and n not in edits and n not in standard and v["rule"]
    }
    selected = ()
    if suggested:
        print("\nProposed domain rules • applied only when selected and confirmed")
        for n, rule in suggested.items():
            _, counts = coerce_feature(base[n], kinds[n], rule, utc_now())
            print(" ", n, rule, "• additional missing values", counts["invalid_domain"])
        accept = ask("Accept proposed rules", "none", ("none", "select", "all"))
        if accept == "all":
            selected = tuple(suggested)
        elif accept == "select":
            selected = select_many(base, "Features whose proposed rules to accept", suggested)
    rules = {**standard, **{n: r for n, r in edits.items() if r}}
    rules.update({n: suggested[n] for n in selected})
    plan = Plan(
        strategy=method,
        metric=metric,
        test_fraction=frac,
        key=key,
        family=family,
        cost=cost,
        positive_label=positive,
        exclude=excluded,
        kinds=kinds,
        rules=rules,
        orders=orders,
        normalize=normal,
        merges=merges,
    )
    repeats = int(repeated_rows(base, goal, plan).sum())
    if repeats:
        print(f"{repeats} rows repeat another row in everything except IDs and excluded columns.")
        print("Remove them if they are the same record. Keep them if they are different people or events.")
        plan.drop_repeats = ask("Remove these repeated rows?", "no", ("yes", "no")) == "yes"
    validate_plan(base, goal, plan)
    _, preview = transform_features(base, goal, plan, preview=True)
    print("\nGATE B   /   Review")
    print(f"{method} • {frac:.1%} test • key {key} • seed {plan.seed} • {family} • {metric}")
    if positive:
        print("Positive class", positive, "• error preference", cost)
    print("Keep", {n: kinds[n] for n in base if n in kept})
    print("Excluded", list(excluded), "• normalized text", list(normal), "• ordinal levels", orders)
    print("Rules awaiting confirmation", rules or "none")
    print("Spellings to merge", merges or "none", "• remove repeated rows", plan.drop_repeats)
    unsupported = [n for n in base if n in kept and kinds[n] in {"id", "metadata", "text", "empty"}]
    if unsupported:
        print(
            "Kept in the CSV, but ID, metadata, free text and empty fields rarely help a model",
            unsupported,
        )
    print("New missing values if confirmed", preview or "none")
    remaining = [n for n in flagged if n in kept]
    if remaining:
        print("Flagged fields still included", remaining)
    return plan, preview


def confirm_date_order(data):
    """Ask once when dates such as 06/02/2025 could mean two different days."""
    found = {n: date_order(s) for n, s in data.items()}
    found = {n: v for n, v in found.items() if v[0] and type_hint(data[n]) == "date"}
    if not found:
        return
    for name, (count, _, example) in found.items():
        print(f"{count} dates in {name} fit two readings, such as {example}.")
    proofs = {proof for _, proof, _ in found.values()}
    default = proofs.pop() if len(proofs) == 1 else ""
    if default:
        print(f"Other dates in the file show that the {default} comes first.")
    settings.DAY_FIRST = ask("Which comes first in these dates?", default, ("day", "month")) == "day"
    data.attrs.setdefault("source", {})["day_first"] = settings.DAY_FIRST


def interactive(data=None, generate=None):
    events = []
    try:
        if data is None:
            data = load_user_data()
        if data.dropna(how="all").drop_duplicates().shape[0] < 2:
            print("The file needs at least two distinct nonempty records.")
            return None
        menu_columns(data)
        if generate:
            print(
                "ChatGPT (OpenAI) may receive headings, type hints, task, description and column statistics such as the share of blanks and the usual range. No cell values. Omit sensitive text."
            )
            if ask("Use ChatGPT for this file?", "yes", ("yes", "no")) == "no" or not connect_chatgpt():
                generate = None
        record(
            events,
            "AI settings",
            enabled=generate is not None,
            model=settings.OPENAI_MODEL if generate else None,
        )
        confirm_date_order(data)
        print("Inspecting columns…")
        schema = {n: type_hint(s) for n, s in data.items()}
        while True:
            goal, base, counts = choose_goal(data, schema, generate, events)
            print("\nRaw quality • before row removal")
            kinds = kinds_after_cleaning(schema, base)
            raw = quality_report(data, goal, kinds)
            record(events, "structural cleaning", counts=counts)
            show_quality(raw)
            raw["target"] = target_health(base, goal)
            print("Row counts", counts, "• usable rows", len(base))
            print("Usable target", {k: v for k, v in raw["target"].items() if k not in ("class_counts", "warnings")})
            if goal.task == "classification" and len(raw["target"]["class_counts"]) <= 20:
                print(raw["target"]["class_counts"])
            if counts["mostly_empty_columns_removed"]:
                print("Removed, mostly empty", counts["mostly_empty_columns_removed"])
            raw["blank_target_groups"] = blank_target_groups(data, goal, kinds)
            for message in blank_target_messages(raw["blank_target_groups"], goal.target):
                print("Warning •", message)
            disputed = label_conflicts(base, goal, kinds)
            raw["disputed_records"] = disputed
            if disputed:
                print(
                    f"Disputed answers • {len(disputed)} rows have the same reference and inputs "
                    "but different target values. Ask the data owner which are correct."
                )
                print("  First record numbers", disputed[:10])
            advice = column_advice({n: kinds[n] for n in base}, goal, generate)
            show_notes(advice)
            record(events, "column advice", **advice)
            while True:
                try:
                    plan, preview = choose_plan(base, goal, raw, advice, generate, events)
                    choice = gate(
                        "B", events, {"plan": asdict(plan), "preview": preview}, ("back",)
                    )
                    if choice == "back":
                        break
                    if choice == "edit":
                        continue
                    result = split_prepared(data, base, counts, goal, plan, raw, events)
                    print(
                        f"\nSplit complete • {len(result.X_train):,} train / {len(result.X_test):,} test • {result.X_train.shape[1]} features"
                    )
                    print("Training missing values", int(result.X_train.isna().sum().sum()))
                    if result.manifest["matching_feature_rows"]:
                        print(
                            "Review repeated feature patterns across splits. Matching test rows",
                            result.manifest["matching_feature_rows"],
                        )
                    for name, count in result.manifest["shared_across_split"].items():
                        print(
                            f"Warning • {count} values of {name} are in both train and test. "
                            "Use a group split if the model must work for new ones."
                        )
                    if result.train_quality["target_warnings"]:
                        print("Training leakage warnings", result.train_quality["target_warnings"])
                    result.advisor = generate
                    print("Next • run step 2 to prepare the train and test files for models")
                    return result
                except (ValueError, TypeError, OverflowError, csv.Error) as exc:
                    print("Plan needs revision.", exc)
                    record(events, "validation issue", reason=str(exc))
                    retry = ask("Change plan or goal?", "plan", ("plan", "goal", "stop"))
                    if retry == "goal":
                        break
                    if retry == "stop":
                        raise Cancelled
    except (Cancelled, KeyboardInterrupt, EOFError):
        print("Stopped without exporting a new split.")
        return None
