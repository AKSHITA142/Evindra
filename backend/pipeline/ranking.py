"""Box 3, part 2. Compare on train, tune the best two, then use the test set once."""

import json
import math
import time

import numpy as np
import pandas as pd
from scipy.stats import kruskal

try:
    import xgboost  # Optional. Colab has it. Without it, one candidate model fewer is compared.
except Exception:
    xgboost = None

from . import live, settings
from .chatgpt import ai_object
from .decisions import DECISION_CACHE, SMALL_TRAIN, number_shape
from .helpers import record, short
from .improve import WORDS, next_steps, show
from .models import (
    GROUPINGS, LOWER_IS_BETTER, Learner, MIN_RECALL, MODELS, MODEL_NAMES, ReadyModel, baseline_scores,
    clearly_better, likely_positive, prepare_folds, sample_train, score_all, signed,
)
from .plan import BINARY_METRICS, Goal
from .prompts import ask


class Arena:
    """Runs every comparison on the same folds and within the same time limit."""

    def __init__(self, folds, task, positive, stop_at):
        self.folds, self.task, self.positive, self.stop_at = folds, task, positive, stop_at
        self.waited = 0.0  # Seconds spent waiting for the AI
        self.runs = []  # Everything that was tried
        parts = []
        for f in folds:
            X, X_new = f["linear"]
            parts.append(baseline_scores(task, X, f["y"], X_new, f["y_new"], positive))
        self.baseline = self.collect(parts)
        self.share = None if positive is None else float(np.mean([np.mean(f["y_new"] == positive) for f in folds]))

    @staticmethod
    def collect(parts):
        return {m: [p.get(m, math.nan) for p in parts] for m in sorted(set().union(*parts))}

    def run(self, name, params):
        version = {**MODELS, **GROUPINGS}[name]["version"]
        new, old, seconds = [], [], []
        for i, f in enumerate(self.folds):
            X, X_new = f[version]
            start = time.monotonic()
            learner = Learner(name, params, self.task).fit(X, f["y"])
            seconds.append(time.monotonic() - start)
            look = np.random.default_rng(settings.SEED).permutation(len(X))[:5000]
            for box, data, y in ((new, X_new, f["y_new"]), (old, X[look], None if f["y"] is None else f["y"][look])):
                box.append(score_all(self.task, data, y, learner.predict(data), learner.margin(data, self.positive), self.positive))
            used = time.monotonic() - start
            if i + 1 < len(self.folds) and time.monotonic() + used * (len(self.folds) - i - 1) > self.stop_at:
                raise TimeoutError("not enough time left")
        row = {"model": name, "params": dict(params), "scores": self.collect(new), "train_scores": self.collect(old), "seconds": float(np.mean(seconds)), "tuned_by": None}
        self.runs.append(row)
        return row

    def concern(self, row, metric):
        """Recall and precision can be perfect for a useless model. Such a model must not win."""
        if metric == "recall" and average(row, "recall") >= MIN_RECALL and average(row, "precision") <= self.share:
            return "it finds positives only by calling almost everything positive"
        if metric in ("recall", "precision") and average(row, "recall") < MIN_RECALL:
            return f"it finds fewer than {MIN_RECALL:.0%} of the positives"
        return ""

    def rank(self, rows, metric):
        def key(row):
            value = average(row, metric)
            return (bool(self.concern(row, metric)), -float(signed(metric, value)) if math.isfinite(value) else math.inf, spread(row, metric))
        return sorted(rows, key=key)


def figure(v):
    """Readable numbers, such as 14,430 and 0.8216."""
    return "–" if not math.isfinite(v) else f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def average(row, metric, part="scores"):
    v = np.array(row[part].get(metric, [math.nan]), dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else math.nan


def spread(row, metric):
    v = np.array(row["scores"].get(metric, [math.nan]), dtype=float)
    v = v[np.isfinite(v)]
    return float(v.std()) if len(v) else math.nan


def tuning_ranges(name, row_count, task, log_target):
    """The predefined ranges, limited to what fits this data."""
    info = {**MODELS, **GROUPINGS}[name]
    ranges = dict(info["ranges"])
    for key, share in (("n_neighbors", 3), ("min_samples_leaf", 5), ("n_clusters", 10)):
        if key in ranges:
            kind, low, high = ranges[key]
            ranges[key] = (kind, low, max(low, min(high, row_count // share)))
    if task == "classification" and info.get("weights"):
        ranges["class_weights"] = ("pick", "none", "balanced")
    if log_target:
        ranges["target"] = ("pick", "as it is", "log")
    return ranges


def valid_settings(item, ranges):
    """Accept a proposal only when every name and value is inside the predefined ranges."""
    if not isinstance(item, dict) or not item or set(item) - set(ranges):
        return None
    out = {}
    for key, value in item.items():
        kind, *limits = ranges[key]
        if kind == "pick":
            if value not in limits:
                return None
        else:
            if type(value) not in (int, float) or not math.isfinite(value) or not limits[0] <= value <= limits[1]:
                return None
            if kind == "whole":
                if value != int(value):
                    return None
                value = int(value)
        out[key] = value
    return out


def random_settings(ranges, rng):
    out = {}
    for key, (kind, *limits) in ranges.items():
        if kind == "pick":
            out[key] = limits[int(rng.integers(len(limits)))]
        elif kind == "whole":
            out[key] = int(rng.integers(limits[0], limits[1] + 1))
        elif kind == "log":
            out[key] = float(f"{math.exp(rng.uniform(math.log(limits[0]), math.log(limits[1]))):.3g}")
        else:
            out[key] = round(float(rng.uniform(*limits)), 3)
    return out


def in_words(params):
    return ", ".join(f"{WORDS[k][0]} {show(v)}" for k, v in params.items())


def ask_settings(generate, payload):
    key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    if key not in DECISION_CACHE:
        best = (min if payload["better"] == "lower" else max)(payload["tried"], key=lambda t: t["score"])
        live.show(
            "ai", f"AI is thinking about better settings for {payload['model']}",
            f"Best {payload['metric']} so far: {figure(best['score'])} on new rows, {figure(best['train_score'])} on rows it has seen. Settings: {in_words(best['settings'])}.",
        )
        out = ai_object(
            generate,
            "You tune one model. tried holds cross-validation results on train. Compare train_score with score: a large "
            "difference means the model learns noise and should be simpler, two poor scores mean it should be more flexible. "
            "Suggest up to four new, different settings that are likely to improve the score. Use only the names in ranges and stay "
            'inside each range. Return {"settings":[{"name":value}],"reason":"one short sentence in simple words"}.',
            payload,
        )
        if not isinstance(out.get("settings"), list):
            raise ValueError("Missing settings")
        DECISION_CACHE[key] = {"settings": out["settings"][:4], "reason": short(out.get("reason"))}
    return DECISION_CACHE[key]


def tune(arena, row, metric, goal, ranges, facts, generate, notes, log):
    """The AI proposes settings and cross-validation decides. Without AI, a small random search is used."""
    name, best = row["model"], row
    tried, seen = [row], {json.dumps(row["params"], sort_keys=True)}
    rng = np.random.default_rng(settings.SEED)
    source = "AI" if generate else "random search"
    reason = ""
    for turn in range(2):
        proposals = []
        if source == "AI":
            payload = {
                "brief": goal.brief, "task": goal.task, "metric": metric, "better": "lower" if metric in LOWER_IS_BETTER else "higher",
                "data": facts, "model": MODEL_NAMES[name], "ranges": {k: list(v) for k, v in ranges.items()},
                "tried": [{"settings": t["params"], "score": round(average(t, metric), 5), "spread": round(spread(t, metric), 5), "train_score": round(average(t, metric, "train_scores"), 5)} for t in tried],
            }
            try:
                if time.monotonic() > arena.stop_at:
                    raise TimeoutError
                asked = time.monotonic()
                try:
                    answer = ask_settings(generate, payload)
                finally:  # Waiting for the AI does not use up the time for the models.
                    arena.waited += time.monotonic() - asked
                    arena.stop_at += time.monotonic() - asked
                reason = answer["reason"] or reason
                proposals = [valid_settings(v, ranges) for v in answer["settings"]]
                refused = sum(p is None for p in proposals)
                proposals = [p for p in proposals if p]
                if refused:
                    notes.append(f"{refused} AI settings for {MODEL_NAMES[name]} were outside the allowed ranges and were not used.")
                if not proposals:
                    raise ValueError("No usable settings")
                live.show("ai", f"AI suggests {len(proposals)} {'setting' if len(proposals) == 1 else 'settings'} to test for {MODEL_NAMES[name]}", answer["reason"])
            except Exception as exc:
                notes.append(f"AI tuning unavailable for {MODEL_NAMES[name]} ({type(exc).__name__}). A small random search was used.")
                live.show("default", "AI could not suggest settings", "Random settings are tested instead.")
                source, proposals = "random search", []
        if source != "AI":
            proposals = [random_settings(ranges, rng) for _ in range(4)]
        for p in proposals:
            params = {**best["params"], **p}
            mark = json.dumps(params, sort_keys=True)
            if mark in seen:
                continue
            seen.add(mark)
            try:
                new = arena.run(name, params)
            except TimeoutError:
                notes.append(f"Time limit reached while tuning {MODEL_NAMES[name]}.")
                live.show("models", f"The time for testing {MODEL_NAMES[name]} is used up")
                break
            except Exception as exc:
                notes.append(f"One setting of {MODEL_NAMES[name]} failed ({type(exc).__name__}).")
                continue
            tried.append(new)
            d = signed(metric, new["scores"].get(metric, [])) - signed(metric, best["scores"][metric])
            d = d[np.isfinite(d)]
            # A tiny gain in one lucky fold is not an improvement.
            steady = len(d) > 1 and d.mean() > 1e-9 and d.mean() >= d.std(ddof=1) / math.sqrt(len(d)) and (d > 0).mean() > 0.5
            better = steady and not arena.concern(new, metric)
            live.show(
                "models", f"Tested {MODEL_NAMES[name]} with {in_words(p)}",
                f"{metric} is {figure(average(new, metric))}, and the best before was {figure(average(best, metric))}. "
                + ("This is better, so it is kept." if better else "This is not clearly better, so it is not used."),
            )
            if better:
                best = {**new, "tuned_by": source, "why": reason}
        else:
            continue
        break
    changed = best is not row
    text = f"{len(tried) - 1} settings tried. " + (
        f"{metric} went from {figure(average(row, metric))} to {figure(average(best, metric))}." if changed else "None was reliably better, so the starting values stay."
    )
    if reason and best["tuned_by"] == "AI":
        text += f" AI reason: {best['why']}"
    elif reason:
        text += f" AI idea, not used: {reason}"
    log("tuning", MODEL_NAMES[name], best["params"], text, best["tuned_by"] or "rule")
    return best


def compare_metrics(arena, rows, chosen, suggested):
    """Scores of two metrics cannot be compared, so compare the models they pick."""
    a, b = arena.rank(rows, chosen)[0], arena.rank(rows, suggested)[0]
    if a["model"] == b["model"]:
        return False, f"{chosen} and {suggested} both pick {MODEL_NAMES[a['model']]}."

    def share(metric, high, low):
        """The difference as a part of what the better model gains over simple guessing."""
        top, base = (float(signed(metric, average(r, metric))) for r in (high, {"scores": arena.baseline}))
        return (top - float(signed(metric, average(low, metric)))) / max(top - base, 1e-9)

    # The recommendation wins when its gain is clear and at least twice what is lost on the user's metric.
    wins_clearly = clearly_better(suggested, b["scores"][suggested], a["scores"][suggested])
    loses_little = share(suggested, b, a) >= 2 * share(chosen, a, b)
    names = MODEL_NAMES[a["model"]], MODEL_NAMES[b["model"]]
    if loses_little and wins_clearly:
        return True, f"{suggested} picks {names[1]}. On {suggested} it gets {figure(average(b, suggested))} against {figure(average(a, suggested))} for {names[0]}, and on {chosen} {figure(average(b, chosen))} against {figure(average(a, chosen))}."
    return False, f"{suggested} would pick {names[1]}, but the gain is too small compared with {names[0]}."


def find_errors(result, task, y, pred, labels):
    """Where the recommended model is wrong on test."""
    lines = []
    if task == "classification":
        wrong = y != pred
        lines.append(f"{int(wrong.sum())} of {len(y)} test rows are wrong ({wrong.mean():.1%}).")
        if len(labels) <= 10:
            for i, label in enumerate(labels):
                real, said = y == i, pred == i
                if real.any():
                    right = f"{(real & said).sum() / said.sum():.0%} of its {label} answers are right" if said.any() else f"it never answers {label}"
                    lines.append(f"{label}: finds {(real & said).sum()} of {real.sum()} ({(real & said).sum() / real.sum():.0%}), and {right}.")
        if wrong.any() and len(labels) > 2:
            (a, b), n = pd.Series(list(zip(y[wrong], pred[wrong]))).value_counts().index[0], pd.Series(list(zip(y[wrong], pred[wrong]))).value_counts().iloc[0]
            lines.append(f"The most common mistake is {labels[int(a)]} read as {labels[int(b)]} ({n} rows).")
        loss = wrong.astype(float)
    else:
        loss = np.abs(y - pred)
        lines.append(f"Half of the test rows are off by less than {figure(np.median(loss))}, and one in ten by more than {figure(np.quantile(loss, 0.9))}.")
        bias = float((pred - y).mean())
        if len(y) > 2 and abs(bias) > 2 * (pred - y).std(ddof=1) / math.sqrt(len(y)):
            lines.append(f"On average the predictions are too {'high' if bias > 0 else 'low'} by {figure(abs(bias))}.")
        if len(y) >= 40:
            part = pd.qcut(pd.Series(y), 4, duplicates="drop")
            means = pd.Series(loss).groupby(part, observed=True).mean()
            if len(means) > 1 and means.max() > 1.5 * means.min():
                lines.append(f"Errors are largest for real values from {figure(means.idxmax().left)} to {figure(means.idxmax().right)} (average {figure(means.max())}, elsewhere as low as {figure(means.min())}).")
    checks = []
    kinds = result.manifest["plan"]["kinds"]
    for c, s in result.X_test.items():
        if kinds.get(c) not in ("nominal", "binary", "ordinal"):
            continue
        g = s.astype("string").fillna("(blank)").to_numpy()
        names, counts = np.unique(g, return_counts=True)
        names = names[counts >= 20]
        if len(names) < 2 or np.ptp(loss) == 0:
            continue
        parts = [loss[g == v] for v in names]
        try:
            p = kruskal(*parts)[1]
        except ValueError:  # No differences at all.
            continue
        means = [float(v.mean()) for v in parts]
        checks.append((p, c, names[int(np.argmax(means))], max(means), names[int(np.argmin(means))], min(means)))
    checks = sorted(v for v in checks if math.isfinite(v[0]))
    if checks and checks[0][0] < 0.01 / len(checks):
        _, c, worst, high, good, low = checks[0]
        show = (lambda v: f"{v:.0%} wrong") if task == "classification" else (lambda v: f"average error {figure(v)}")
        lines.append(f"It works worse for {c} = {worst} ({show(high)}) than for {c} = {good} ({show(low)}).")
    return lines


def read_result(arena, top, metric, test, base_test, notes):
    """Plain sentences about the baseline, overfitting and the test score."""
    first, lines = top[0], []
    cv, train = average(first, metric), average(first, metric, "train_scores")
    base = average({"scores": arena.baseline}, metric)
    name = MODEL_NAMES[first["model"]]
    beats = clearly_better(metric, first["scores"][metric], arena.baseline[metric])
    if arena.task == "clustering":
        lines.append(
            f"{name} finds real groups: {metric} {figure(cv)}, against {figure(base)} after the columns were shuffled." if beats
            else f"No clear groups were found ({metric} {figure(cv)}, against {figure(base)} after the columns were shuffled). Do not rely on these groups."
        )
    elif beats:
        lines.append(f"{name} beats simple guessing: {metric} {figure(cv)} against {figure(base)}.")
    else:
        lines.append(f"No model is clearly better than simple guessing ({metric} {figure(cv)} against {figure(base)}). The features say little about the target, so do not rely on these predictions.")
    equal = [MODEL_NAMES[r["model"]] for r in top[1:] if not arena.concern(r, metric) and not clearly_better(metric, first["scores"][metric], r["scores"][metric])]
    if beats and equal:
        lines.append(f"{', '.join(equal)} {'is' if len(equal) == 1 else 'are'} practically as good. The difference is within normal variation.")
    gain, learned = float(signed(metric, train) - signed(metric, cv)), float(signed(metric, train) - signed(metric, base))
    gap = gain / learned if learned > 0 and gain > 2 * spread(first, metric) else 0  # How much of what it learned works only on seen rows.
    if arena.task != "clustering" and gap > 0.5:
        lines.append(f"Overfitting: it scores {figure(train)} on rows it has seen and {figure(cv)} on new rows. More rows or a simpler model may help.")
    elif arena.task != "clustering" and gap > 0.25:
        lines.append(f"Some overfitting: it scores {figure(train)} on rows it has seen and {figure(cv)} on new rows. Trust the score on new rows.")
    elif arena.task != "clustering" and beats:
        lines.append(f"No strong overfitting: {figure(train)} on seen rows, {figure(cv)} on new rows.")
    value = test[0].get(metric)
    if value is None:
        lines.append(f"{metric} cannot be measured on this test set.")
    else:
        away = abs(value - cv)
        close = away <= 2 * max(spread(first, metric), 1e-9)
        lines.append(f"Test {metric} is {figure(value)}" + (f", {'shuffled data' if arena.task == 'clustering' else 'simple guessing'} gets {figure(base_test[metric])}. " if metric in base_test else ". ") + (
            "This is close to the cross-validation score." if close else
            "This is " + ("better" if float(signed(metric, value)) > float(signed(metric, cv)) else "worse") + " than cross-validation suggested, so expect scores to vary."
        ))
    return beats, lines


def recommend_models(result, ask_user=True, settled=None, on_better=None):
    """Box 3. Rank on train, tune the best two, then use the test set once.

    on_better(metric, suggested, why) runs when the recommended metric works better, before the test set is used.
    The website raises an exception there, asks the user, and calls this again with settled.
    """
    if result is None or not result.ready:
        print("Run steps 1 and 2 first.")
        return None
    if result.models:
        print("The models are already final for these settings. The test set is used only once, so here is the saved result.")
        show_models(result.models)
        return result.models
    ready, plan = result.ready, result.manifest["plan"]
    goal = Goal(**result.manifest["goal"])
    task, rows = goal.task, len(result.X_train)
    records, notes = [], []

    def log(step, item, chosen, reason, by):
        records.append({"step": step, "item": item, "chosen": chosen, "reason": reason, "decided_by": by, "review": by == "AI"})

    print("BOX 3   /   Model recommendation")
    # Target as numbers
    labels, positive, y, y_test = [], None, None, None
    if task == "classification":
        codes = ready["target_codes"]
        labels = [k for k, _ in sorted(codes.items(), key=lambda v: v[1])]
        y, y_test = (part.astype(str).map(codes).to_numpy(dtype=int) for part in (result.y_train, result.y_test))
        if len(labels) == 2:
            name = plan["positive_label"] or likely_positive(labels, result.y_train.astype(str).value_counts().to_dict())
            positive = codes[name]
    elif task == "regression":
        y, y_test = (pd.to_numeric(part).to_numpy(dtype=float) for part in (result.y_train, result.y_test))
    keys = None
    if plan["key"]:
        keys = result.split_keys.loc[result.X_train.index]
        keys = keys.astype("int64").to_numpy() if plan["strategy"] == "time" else keys.astype(str).to_numpy()

    # 1 · Metric, confirmed in box 1
    metric = plan["metric"]
    choice = next((h for h in reversed(result.manifest["history"]) if h["action"] == "metric choice"), {})
    suggested = choice.get("metric", metric)
    if settled:  # Gate C already fixed the metric.
        metric = settled["metric"]
    standard = (settled or {}).get("start_values", [])

    # 2 · Candidate models
    table = GROUPINGS if task == "clustering" else MODELS
    columns = max(v["train"].shape[1] for v in ready["versions"].values())
    skew = number_shape(pd.Series(y))["skew"] if task == "regression" else 0
    log_target = task == "regression" and y.min() >= 0 and skew > 1
    facts = {"rows": rows, "columns": columns}
    imbalance = 1.0
    if task == "classification":
        counts = np.bincount(y)
        imbalance = counts.max() / max(1, counts[counts > 0].min())
        facts["class_percentages"] = [round(100 * c / rows, 1) for c in sorted(counts, reverse=True)[:20]]
    elif task == "regression":
        facts["target_skew"] = skew
    # These metrics care about the rare class, so its rows count more. Tuning may change this.
    balance = task == "classification" and imbalance >= 1.5 and metric in ("recall", "f2", "f1_macro", "balanced_accuracy")
    starts, skipped = [], {}
    for name, info in table.items():
        if name == "xgboost" and xgboost is None:
            skipped[name] = "not installed"
        elif rows > info.get("most", math.inf):
            skipped[name] = f"too slow for {rows:,} rows"
        elif rows < info.get("least", 0):
            skipped[name] = f"needs at least {info['least']} rows"
        else:
            start = dict(info["start"])
            if task == "classification" and info.get("weights"):
                start["class_weights"] = "balanced" if balance else "none"
            if log_target:
                start["target"] = "as it is"
            starts.append((name, start))
    log("candidates", "all", [n for n, _ in starts], f"Every predefined {task} model that fits this data size, plus a simple baseline.", "rule")
    if balance:
        log("class weights", "all", "balanced", f"The classes are uneven ({imbalance:.1f} to 1) and {metric} cares about the rare class.", "rule")

    live.show("models", f"Comparing {len(starts)} models: {', '.join(MODEL_NAMES[n] for n, _ in starts)}", "Each one learns from a part of the training rows and is tested on the rest. The test set stays locked.")

    # 3 · Rank with cross-validation on train
    take = sample_train(rows, columns, y, keys, plan, task)
    begin = time.monotonic()
    folds, how = prepare_folds(result, take, y, keys, plan, task, sorted(ready["versions"]) if task != "clustering" else ["linear"])
    arena = Arena(folds, task, positive, begin + settings.MODEL_SECONDS * 0.6)
    print(f"Comparing {len(starts)} models on {len(take):,} train rows in {len(folds)} folds, {how}. The test set stays locked.")
    board = []
    for name, start in starts:
        options = [{**start, "n_clusters": k} for k in (2, 3, 4, 5, 6, 8) if k <= len(take) // 10 or k == 2] if task == "clustering" else [start]
        found = []
        try:
            for params in options:
                if time.monotonic() > arena.stop_at:
                    raise TimeoutError("the time limit was reached")
                found.append(arena.run(name, params))
        except TimeoutError as exc:
            if not found:
                skipped[name] = str(exc)
        except Exception as exc:
            if not found:
                skipped[name] = f"failed ({type(exc).__name__})"
        found = [r for r in found if math.isfinite(average(r, metric))]
        if found:
            board.append(arena.rank(found, metric)[0])
            live.show("models", f"{MODEL_NAMES[name]}: {metric} {figure(average(board[-1], metric))}", f"{'Shuffled data' if task == 'clustering' else 'Simple guessing'} gets {figure(average({'scores': arena.baseline}, metric))}. {'Lower' if metric in LOWER_IS_BETTER else 'Higher'} is better.")
        elif name not in skipped:
            skipped[name] = f"{metric} could not be measured"
        if name in skipped:
            live.show("models", f"{MODEL_NAMES[name]} was not compared", f"Reason: {skipped[name]}.")
    if not board:
        raise ValueError("No model could be compared. " + "; ".join(f"{MODEL_NAMES[n]}: {w}" for n, w in skipped.items()))

    # Check the chosen metric against the recommended one, using the models they pick
    final_metric = metric
    if not settled and suggested != metric and all(math.isfinite(average(r, suggested)) for r in board):
        better, why = compare_metrics(arena, board, metric, suggested)
        if better and on_better:
            on_better(metric, suggested, why)
        if better and ask_user:
            print(f"\nYou chose {metric}. My recommendation was {suggested}, and it works better here. {why}")
            answer = ask(f"Use my recommendation {suggested}, or keep your choice {metric}?", options=("recommended", "keep"))
            final_metric = suggested if answer == "recommended" else metric
        elif better:
            notes.append(f"The recommended metric {suggested} may suit this data better. {why}")
        else:
            print(f"Metric check • your choice {metric} stays. {why}")
        log("metric check", metric, final_metric, why, "user" if better and ask_user else "rule")
        record(result.manifest["history"], "metric check on models", chosen=metric, recommended=suggested, final=final_metric, reason=why)
    metric = final_metric
    board = arena.rank(board, metric)
    for row in board:
        if arena.concern(row, metric):
            notes.append(f"{MODEL_NAMES[row['model']]} is ranked last because {arena.concern(row, metric)}.")
    top = board[:5]
    live.show("models", f"{MODEL_NAMES[top[0]['model']]} is in front", f"The order is {', '.join(MODEL_NAMES[r['model']] for r in top)}. The first two are improved next." if len(top) > 1 else "")
    log("ranking", "top 5", [r["model"] for r in top], f"Best average {metric} over {len(folds)} folds of train.", "rule")

    # 4 · Tune the best two inside the predefined ranges
    print(f"Tuning {' and '.join(MODEL_NAMES[r['model']] for r in top[:2])}…")
    for i, row in enumerate(top[:2]):
        if MODEL_NAMES[row["model"]] in standard:
            log("tuning", MODEL_NAMES[row["model"]], "start values", "Chosen by the user at Gate C.", "user")
            continue
        arena.stop_at = begin + settings.MODEL_SECONDS * (0.8 if i == 0 else 1.0) + arena.waited
        ranges = tuning_ranges(row["model"], len(take), task, log_target)
        top[i] = tune(arena, row, metric, goal, ranges, facts, result.advisor, notes, log)
    top = arena.rank(top, metric)
    live.show("models", f"{MODEL_NAMES[top[0]['model']]} is the best model", f"{metric} is {figure(average(top[0], metric))}. It is now checked once on the locked test set.")

    # 5 · Fit on all of train, then use the test set once
    print("Final check on the test set, once…")
    if result.test_uses:
        notes.append(f"The test set was already used {result.test_uses} time(s) for other settings. Compare by cross-validation, because the test score may now be slightly too good.")
    result.test_uses += 1
    tests, learners = [], []
    for row in top:
        v = ready["versions"][{**MODELS, **GROUPINGS}[row["model"]]["version"]]
        X, X_new = v["train"].to_numpy(dtype=float), v["test"].to_numpy(dtype=float)
        learner = Learner(row["model"], row["params"], task).fit(X, y)
        learners.append(learner)
        tests.append(score_all(task, X_new, y_test, learner.predict(X_new), learner.margin(X_new, positive), positive))
    first = {**MODELS, **GROUPINGS}[top[0]["model"]]["version"]
    v = ready["versions"][first]
    X, X_new = v["train"].to_numpy(dtype=float), v["test"].to_numpy(dtype=float)
    base_test = baseline_scores(task, X, y, X_new, y_test, positive)
    pred = learners[0].predict(X_new)
    beats, reading = read_result(arena, top, metric, tests, base_test, notes)
    live.show("models", "Final check finished", " ".join(reading))
    if rows < SMALL_TRAIN:
        reading.append(f"Only {rows} train rows. The order of the models is mostly luck, so collect more data before you rely on it.")
    if task != "clustering" and len(y_test) < 100:
        reading.append(f"The test set has only {len(y_test)} rows, so its score can easily move a few points.")
    family = plan["family"]
    if family in ("linear", "tree"):
        fits = [r for r in board if ("linear" if r["model"] == "linear" else "tree" if MODELS.get(r["model"], {}).get("version") == "tree" else "") == family]
        if fits and fits[0]["model"] != top[0]["model"]:
            reading.append(f"You planned a {family} model. The best one of that kind is {MODEL_NAMES[fits[0]['model']]} with {metric} {figure(average(fits[0], metric))}.")
    if task == "clustering":
        sizes = np.bincount(pred.astype(int))
        errors = ["Group sizes in test: " + ", ".join(str(int(v)) for v in sizes) + "."]
        shown = [f"group {int(v) + 1}" for v in pred]
    else:
        errors = find_errors(result, task, y_test, pred, labels)
        shown = [labels[int(v)] for v in pred] if labels else pred
    predictions = pd.DataFrame({"record_index": result.X_test.index})
    if task != "clustering":
        predictions["actual"] = result.y_test.to_numpy()
    predictions["predicted"] = shown

    ranking = pd.DataFrame(
        [
            {
                "rank": i + 1, "model": MODEL_NAMES[r["model"]], "cv_mean": average(r, metric), "cv_spread": spread(r, metric),
                "train_mean": average(r, metric, "train_scores"), "test": t.get(metric, math.nan), "fit_seconds": round(r["seconds"], 3),
                "tuned_by": r["tuned_by"] or "", "settings": json.dumps(r["params"]),
            }
            for i, (r, t) in enumerate(zip(top, tests))
        ]
    )
    winner = top[0]["model"]
    improve = next_steps(winner, top[0]["params"], [r["params"] for r in arena.runs if r["model"] == winner], tuning_ranges(winner, len(take), task, log_target), beats)
    result.models = {
        "improve": improve, "metric": metric, "recommended_metric": settled["recommended_metric"] if settled else suggested, "start_values": list(standard), "fold_scores": top[0]["scores"][metric], "positive": labels[positive] if positive is not None else None,
        "ranking": ranking, "baseline_cv": average({"scores": arena.baseline}, metric), "baseline_test": base_test.get(metric),
        "clustering": task == "clustering", "beats_baseline": beats, "reading": reading, "errors": errors, "notes": notes, "skipped": {MODEL_NAMES[k]: v for k, v in skipped.items()},
        "decisions": records, "test_scores": tests[0], "predictions": predictions, "folds": len(folds), "cv_rows": len(take),
        "best": ReadyModel(v["pipeline"], learners[0], labels or None), "seconds": round(time.monotonic() - begin, 1),
    }
    record(result.manifest["history"], "box 3 finished", metric=metric, best=top[0]["model"], settings=top[0]["params"], beats_baseline=beats, test_uses=result.test_uses)
    show_models(result.models)
    return result.models


def show_models(models):
    metric = models["metric"]
    better = "lower" if metric in LOWER_IS_BETTER else "higher"
    extra = f" • positive class {models['positive']}" if metric in BINARY_METRICS else ""
    print(f"\nTop {len(models['ranking'])} models • {metric}, {better} is better{extra}")
    table = models["ranking"][["rank", "model", "cv_mean", "cv_spread", "test", "fit_seconds", "tuned_by"]]
    print(table.to_string(index=False, float_format=figure))
    print(f"{'Shuffled data' if models['clustering'] else 'Simple guessing'} • cross-validation {figure(models['baseline_cv'])}" + (f" • test {figure(models['baseline_test'])}" if models["baseline_test"] is not None else ""))
    print("The order comes from cross-validation on train. The test score never changes it.")
    print(f"\n{'Recommended' if models['beats_baseline'] else 'Best of the list, but not recommended'} • {models['ranking'].model[0]} • {models['ranking'].settings[0]}")
    for title, lines in (
        ("What this means", models["reading"]),
        ("Where it is wrong", models["errors"]),
        ("Not compared", [f"{n} • {why}" for n, why in models["skipped"].items()]),
        ("Notes", models["notes"]),
    ):
        if lines:
            print("\n" + title)
            for line in lines:
                print("  " + line)
