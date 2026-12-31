"""Box 2, part 1. Decide each step from train only: rules first, ChatGPT for unclear cases, else the safe default."""

import json
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, chi2_contingency, f_oneway
from sklearn.feature_selection import f_classif, f_regression, mutual_info_classif, mutual_info_regression

from . import live, settings
from .chatgpt import ai_object
from .helpers import short
from .splitting import leakage_alerts

SMALL_TRAIN = 50  # Below this many train rows, statistics are shaky and a warning is shown.
MIN_CONFIDENCE = 0.6  # A less confident AI answer is replaced by the rule default.
DECISION_CACHE = {}


def to_number(s):
    """Plain numbers from cleaned data. Never looks at the other rows of the file."""
    if str(s.dtype) == "category":
        s = s.astype("string")
    return pd.to_numeric(s, errors="coerce").astype("float64").replace([np.inf, -np.inf], np.nan)


def to_text(s):
    known = s.notna()
    if pd.api.types.is_float_dtype(s):  # 3 becomes 3.0 when a file has blanks in that column. Both mean the same.
        s = pd.Series([str(int(v)) if k and abs(v) < 1e15 and v == int(v) else str(v) for v, k in zip(s, known)], index=s.index, dtype=object)
    return s.astype("string").str.strip().astype(object).where(known, None)


def to_date(s):
    return pd.to_datetime(s, utc=True, errors="coerce")


def group_of(kind):
    return {
        "discrete": "number", "continuous": "number", "nominal": "category",
        "binary": "binary", "ordinal": "ordinal", "date": "date",
    }.get(kind, "other")


def rounded_range(low, high):
    """Two digits, or finer when the values are close together for their size, like years."""
    width = float(high) - float(low)
    out = []
    for q in (float(low), float(high)):
        if not math.isfinite(q) or q == 0:
            out.append(q)
            continue
        places = 1 - math.floor(math.log10(abs(q)))
        if math.isfinite(width) and width > 0:
            places = max(places, -math.floor(math.log10(width / 2)))
        out.append(float(round(q, places)))
    return tuple(out)


def number_shape(x):
    """Summary of a numeric column. Contains no cell values."""
    v = x.dropna()
    out = {"skew": 0.0, "outliers": 0.0, "far_outliers": 0.0, "zeros": 0.0, "negative": False, "flat_middle": False}
    if len(v) >= SMALL_TRAIN:  # Rounded, so the AI can judge the scale without seeing cell values.
        out["usual_low"], out["usual_high"] = rounded_range(*v.quantile([0.05, 0.95]))
    if len(v) < 3 or v.nunique() < 2:
        return out
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    skew = float(v.skew())
    out["skew"] = round(skew, 3) if math.isfinite(skew) else 0.0
    out["zeros"] = round(float((v == 0).mean()), 4)
    out["negative"] = bool((v < 0).any())
    # With identical quartiles, every other value would look like an outlier.
    out["flat_middle"] = bool(iqr <= 0)
    if iqr <= 0:
        out["farthest_in_std"] = round(float((v - v.mean()).abs().max() / v.std()), 1)
    if iqr > 0:
        out["outliers"] = round(float(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).mean()), 4)
        out["far_outliers"] = round(float(((v < q1 - 3 * iqr) | (v > q3 + 3 * iqr)).mean()), 4)
        out["farthest_in_iqr"] = round(float(max(v.max() - q3, q1 - v.min()) / iqr), 1)
    return out


def visible_facts(f):
    """Facts for the AI and the log. An outlier share that cannot be measured is shown as null, not as zero."""
    return {**f, "outliers": None, "far_outliers": None} if f.get("flat_middle") else dict(f)


def column_facts(s, kind):
    group = group_of(kind)
    filled = s.astype("string")
    facts = {
        "kind": kind,
        "group": group,
        "rows": len(s),
        "missing": round(float(s.isna().mean()), 4),
        "unique": int(s.nunique()),
        "top_share": round(float(filled.value_counts(normalize=True, dropna=False).max()), 4) if len(s) else 1.0,
        "small": len(s) < SMALL_TRAIN,
    }
    if group == "number":
        facts.update(number_shape(to_number(s)))
    return facts


def lopsided(f):
    return abs(f["skew"]) > 1 or f["outliers"] > 0.01


def even(f):
    return abs(f["skew"]) < 0.5 and f["outliers"] <= 0.01


def measured(f):
    """True when the spread can be measured well enough for the outlier rules."""
    return not f["flat_middle"] and not f["small"]


def few_values(f):
    return f["kind"] == "discrete" and f["unique"] <= 10


@dataclass(frozen=True)
class Rule:
    step: str
    group: str
    action: str
    priority: int
    when: object
    reason: str


# Only well-established rules are listed. Every other case has no rule on purpose and goes to the AI.
# The highest priority wins. Equal priorities with different actions are a conflict.
RULES = (
    # Blank values
    Rule("blanks", "number", "median", 9, lambda f: f["missing"] == 0, "No blanks in train. The train median is kept ready for blanks in new data."),
    Rule("blanks", "number", "median", 5, lambda f: 0 < f["missing"] < 0.05 and lopsided(f), "Under 5% blank, and skewed or with outliers."),
    Rule("blanks", "number", "mean", 5, lambda f: 0 < f["missing"] < 0.05 and even(f), "Under 5% blank and roughly even on both sides."),
    Rule("blanks", "number", "median_flag", 5, lambda f: 0.05 <= f["missing"] <= 0.40 and lopsided(f), "5 to 40% blank, and skewed or with outliers."),
    Rule("blanks", "number", "mean_flag", 5, lambda f: 0.05 <= f["missing"] <= 0.40 and even(f), "5 to 40% blank and roughly even on both sides."),
    Rule("blanks", "category", "mode", 5, lambda f: f["missing"] < 0.05, "Under 5% blank, so the most common value is used."),
    Rule("blanks", "category", "unknown", 5, lambda f: 0.05 <= f["missing"] <= 0.40, "5% or more blank, so blanks become their own category."),
    Rule("blanks", "binary", "mode", 5, lambda f: f["missing"] < 0.05, "Under 5% blank, so the most common value is used."),
    Rule("blanks", "ordinal", "median", 5, lambda f: f["missing"] == 0, "No blanks in train. The middle level is kept ready for new data."),
    Rule("blanks", "date", "median", 5, lambda f: f["missing"] == 0, "No blanks in train. The middle date is kept ready for new data."),
    *(
        Rule("blanks", g, "flag_only", 8, lambda f: f["missing"] > settings.MAX_EMPTY_SHARE, "Over 60% blank in train. Only the fact that a value exists is reliable.")
        for g in ("number", "category", "binary", "ordinal", "date")
    ),
    # Outliers and skew, used in the linear version only. Very far values may be genuine or errors, so the AI judges them.
    Rule("outliers", "number", "keep", 9, lambda f: f["unique"] < 3, "Fewer than three values, so there is nothing to reshape."),
    Rule("outliers", "number", "keep", 5, lambda f: measured(f) and f["outliers"] == 0 and abs(f["skew"]) <= 1, "No outliers or strong skew."),
    Rule("outliers", "number", "log", 5, lambda f: measured(f) and f["far_outliers"] == 0 and f["skew"] > 1 and not f["negative"], "Long tail of large values and nothing below zero."),
    Rule("outliers", "number", "yeo_johnson", 5, lambda f: measured(f) and f["far_outliers"] == 0 and f["skew"] > 1 and f["negative"], "Long tail of large values, and a log cannot handle values below zero."),
    Rule("outliers", "number", "cap", 5, lambda f: measured(f) and f["far_outliers"] == 0 and 0 < f["outliers"] <= 0.05 and abs(f["skew"]) <= 1, "A few values lie just outside the usual range."),
    # Turning categories into numbers
    Rule("encoding", "binary", "binary", 5, lambda f: True, "Two values become 0 and 1."),
    Rule("encoding", "ordinal", "ordinal", 5, lambda f: True, "The confirmed order becomes 0, 1, 2 and so on."),
    Rule("encoding", "category", "onehot", 5, lambda f: f["unique"] <= 10, "Up to 10 values, so each value gets its own 0/1 column."),
    Rule("encoding", "category", "onehot_rare", 5, lambda f: 10 < f["unique"] <= 50, "11 to 50 values. One column each, with rare values grouped."),
    Rule("encoding", "category", "frequency", 5, lambda f: 10 < f["unique"] <= 50, "11 to 50 values. Each value becomes its share of train."),
    Rule("encoding", "category", "frequency", 5, lambda f: f["unique"] > 50, "Over 50 values, so each value becomes its share of train."),
    # Scaling, used in the linear version only
    Rule("scaling", "number", "standard", 6, lambda f: f["flat_middle"], "The middle values are identical, so only mean and deviation can be used."),
    Rule("scaling", "number", "robust", 5, lambda f: not f["flat_middle"] and f["outliers"] > 0.05, "Many values outside the usual range remain."),
    Rule("scaling", "number", "standard", 5, lambda f: not f["flat_middle"] and (f["outliers"] <= 0.05 or abs(f["skew"]) > 1), "No heavy outliers remain, or the column is clearly skewed."),
    # Whole numbers with few values can be amounts or labels. Only their meaning tells, so the AI judges them.
    Rule("number type", "number", "number", 5, lambda f: not few_values(f) or f["unique"] < 3, "Not a small set of codes, so the confirmed number type is kept."),
)
# What the AI is told about each open decision.
GUIDE = {
    "blanks": "How to fill blanks. Think about what a blank means for this column, for example no previous loan or a skipped question. "
    "mean, median, mode and zero fill in that value. The _flag versions also add a was-missing column. unknown makes blanks their own "
    "category. flag_only keeps nothing but the was-missing column. knn estimates from related columns.",
    "outliers": "How to treat extreme values or a long tail, for linear models only. Judge from the meaning and the usual range whether "
    "extreme values are genuine or errors. keep changes nothing, cap limits them to the usual range, log and yeo_johnson reshape a long tail. "
    "farthest_in_iqr says how many interquartile ranges the most extreme value lies outside the middle half. "
    "outliers is null when flat_middle is true: most values are identical, so the usual check cannot measure outliers. This does not mean there "
    "are none. Use skew, zeros and farthest_in_std, the distance of the most extreme value from the mean in standard deviations.",
    "encoding": "How to turn categories into numbers. onehot makes one column per value, onehot_rare groups rare values first, frequency uses "
    "each value's share of rows, by_version uses onehot_rare for linear models and frequency for tree models.",
    "scaling": "How to scale for linear models. standard suits roughly normal values, robust suits many outliers, minmax suits bounded values.",
    "number type": "Whether whole numbers with few values are amounts where order and distance matter (number) or codes for groups (category).",
    "columns": "Whether to keep a column that the statistics call weak. Keep it only if it is important for this goal in practice.",
    "new feature": "Whether the days between two dates are meaningful for this goal.",
    "reduce": "Whether to combine the columns into fewer principal components that keep 95% of the variation. This makes them harder to explain.",
}


def allowed_actions(step, f):
    """Every action that fits this column. The AI and the user can choose only from these."""
    group = f["group"]
    if step == "blanks":
        base = {
            "number": ("mean", "median", "zero", "mean_flag", "median_flag", "flag_only"),
            "category": ("mode", "unknown", "flag_only"),
            "binary": ("mode", "mode_flag", "flag_only"),
            "ordinal": ("median", "median_flag", "flag_only"),
            "date": ("median", "median_flag", "flag_only"),
        }.get(group, ())
        return base + (("knn",) if group == "number" and f.get("related") and f["rows"] <= 5000 else ())
    if step == "outliers":
        return ("keep", "cap", "yeo_johnson") + (() if f["negative"] else ("log",))
    if step == "encoding":
        return {
            "binary": ("binary",), "ordinal": ("ordinal",),
            "category": ("onehot_rare", "frequency", "by_version") + (("onehot",) if f["unique"] <= 50 else ()),
        }.get(group, ())
    return {
        "scaling": ("standard", "robust", "minmax"),
        "number type": ("number", "category"),
        "columns": ("keep", "leave_out"),
        "reduce": ("skip", "pca"),
    }[step]


def default_action(step, f):
    """The safe choice when no single rule wins and the AI gives no valid answer."""
    if step == "blanks":
        if f["group"] == "category":
            return "unknown"
        fill = "mode" if f["group"] == "binary" else "median"
        return fill if f["missing"] < 0.05 else fill + "_flag"
    if step == "outliers":
        if few_values(f) or f["small"]:
            return "keep"
        if abs(f["skew"]) > 1:
            return "yeo_johnson" if f["negative"] or f["skew"] < 0 else "log"
        return "cap" if 0 < f["outliers"] <= 0.05 else "yeo_johnson" if f["outliers"] > 0.05 else "keep"
    return {
        "encoding": "by_version", "scaling": "standard", "number type": "number",
        "columns": "leave_out", "reduce": "skip",
    }[step]


def match_rules(step, f):
    """Return (action, reason, state). The state is rule, no match or conflict."""
    hits = [r for r in RULES if r.step == step and r.group == f["group"] and r.when(f)]
    if not hits:
        return None, "No fixed rule fits this case.", "no match"
    top = max(r.priority for r in hits)
    best = [r for r in hits if r.priority == top]
    if len({r.action for r in best}) > 1:
        return None, "Rules disagree: " + ", ".join(sorted({r.action for r in best})), "conflict"
    return best[0].action, best[0].reason, "rule"


class Decisions:
    """Applies overrides, then rules, then the AI, then the default. Records every choice."""

    def __init__(self, goal, generate=None, overrides=None, previous=None):
        self.goal = goal
        self.generate = generate
        self.overrides = overrides or {}
        # On a re-run, every decision the user did not touch is reused as it was.
        self.previous = {(d["step"], d["column"]): d for d in (previous or {}).get("decisions", [])}
        before = (previous or {}).get("overrides", {})
        self.touched = {n for n in {*self.overrides, *before} if self.overrides.get(n) != before.get(n)}
        self.records = []
        self.notes = []
        self.stop_at = time.monotonic() + settings.AI_SECONDS

    def log(self, step, column, options, chosen, reason, evidence, by, confidence=None):
        self.records.append(
            {
                "step": step, "column": column, "options_considered": list(options), "chosen": chosen,
                "reason": reason, "evidence": visible_facts(evidence), "decided_by": by, "confidence": confidence,
                "review": by == "AI",
            }
        )
        live.decided(step, column, chosen, reason, by, confidence)

    def ask_ai(self, step, waiting):
        """One batched call for all open columns of a step. Returns only valid, confident answers."""
        answers = {}
        names = list(waiting)
        for start in range(0, len(names), 24):
            part = names[start : start + 24]
            payload = {
                "brief": self.goal.brief, "task": self.goal.task, "target": self.goal.target, "decision": step,
                "about": GUIDE[step],
                "columns": {
                    n: {"facts": visible_facts(waiting[n]["facts"]), "allowed": list(waiting[n]["allowed"]), "why_open": waiting[n]["why"]}
                    for n in part
                },
            }
            key = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            if key not in DECISION_CACHE:
                if time.monotonic() > self.stop_at:
                    self.notes.append(f"AI time limit reached. Rule defaults used for {step}.")
                    live.show("default", "The time for AI is used up", "The safe defaults are used for the rest.")
                    break
                live.asked(step, {n: waiting[n] for n in part})
                try:
                    out = ai_object(
                        self.generate,
                        "You are an experienced data scientist. For each column pick exactly one of its allowed "
                        "actions, judging from its name, its statistics, the brief and the explanation in about. Shares are between 0 and 1. "
                        'Return {"decisions":[{"column":"exact name","action":"...","confidence":0.0,'
                        '"reason":"one short sentence in simple words"}]}.',
                        payload,
                    )
                    if not isinstance(out.get("decisions"), list):
                        raise ValueError("Missing decisions")
                    DECISION_CACHE[key] = out["decisions"]
                except Exception as exc:
                    self.notes.append(f"AI unavailable for {step} ({type(exc).__name__}). Rule defaults used.")
                    live.show("default", "AI could not answer this", "The safe defaults are used instead.")
                    continue
            for item in DECISION_CACHE[key]:
                if not isinstance(item, dict) or not isinstance(item.get("column"), str) or item["column"] not in part:
                    continue
                confidence = item.get("confidence")
                if (
                    item.get("action") in waiting[item["column"]]["allowed"]
                    and type(confidence) in (int, float)
                    and MIN_CONFIDENCE <= confidence <= 1
                    and short(item.get("reason"))
                ):
                    answers.setdefault(item["column"], item)
        return answers

    def settle(self, step, open_items):
        """Open items go to the AI. Anything it does not answer properly gets the default."""
        chosen = {}
        for name, item in open_items.items():
            value = self.given(step, name, item["facts"], item["allowed"])
            if value is not None:
                chosen[name] = value
        open_items = {n: v for n, v in open_items.items() if n not in chosen}
        answers = self.ask_ai(step, open_items) if self.generate and open_items else {}
        for name, item in open_items.items():
            if name in answers:
                a = answers[name]
                chosen[name] = a["action"]
                self.log(step, name, item["allowed"], a["action"], short(a["reason"]), item["facts"], "AI", float(a["confidence"]))
            else:
                chosen[name] = item["default"]
                self.log(step, name, item["allowed"], item["default"], item["why"] + " The safe default was used.", item["facts"], "rule default")
        return chosen

    def given(self, step, name, facts, allowed=None, source=None):
        """What the user chose, or on a re-run what was decided before."""
        value = self.override(step, name, facts, allowed)
        if value is not None:
            return value
        old = self.previous.get((step, name))
        if old is None or old["chosen"] not in (allowed or allowed_actions(step, facts)):
            return None
        if old["evidence"].get("group") != facts.get("group") or (step == "scaling" and (source or name) in self.touched):
            return None  # The column is treated differently now, so this needs a new decision.
        if step == "reduce" and old["decided_by"] == "rule":
            return None
        self.records.append(dict(old))
        return old["chosen"]

    def override(self, step, name, facts, allowed=None):
        value = self.overrides.get(name, {}).get(step)
        if value is None:
            return None
        allowed = allowed or allowed_actions(step, facts)
        if value not in allowed:
            raise ValueError(f"{value} is not possible for {step} of {name}. Choose from {', '.join(allowed)}.")
        self.log(step, name, allowed, value, "Chosen by the user.", facts, "user")
        return value

    def decide(self, step, facts, sources=None):
        chosen, waiting = {}, {}
        for name, f in facts.items():
            value = self.given(step, name, f, source=(sources or {}).get(name))
            if value is None:
                value, reason, state = match_rules(step, f)
                if state == "rule":
                    self.log(step, name, allowed_actions(step, f), value, reason, f, "rule")
                else:
                    waiting[name] = {"facts": f, "allowed": allowed_actions(step, f), "default": default_action(step, f), "why": reason}
            if value is not None:
                chosen[name] = value
        chosen.update(self.settle(step, waiting))
        return chosen


def leak_check(X, y, goal, kinds):
    """Single columns that give the answer away, tested on train only."""
    found = {a["column"]: a["reason"] for a in leakage_alerts(X, y, goal, kinds)}
    if y is None:
        return found
    if goal.task == "classification":
        classes = y.astype(str)
        for name, s in X.items():
            blank = s.isna()
            if name not in found and min(blank.sum(), (~blank).sum()) >= 10 and classes.nunique() > 1:
                table = pd.crosstab(blank, classes)
                if ((table > 0).sum(axis=0) == 1).all() and (table.gt(0).sum(axis=1) >= 1).all():
                    found[name] = "whether the value is blank already gives the answer"
            if name not in found and classes.nunique() == 2 and group_of(kinds[name]) in ("number", "date"):
                x = to_date(s).astype("int64").where(s.notna()) if kinds[name] == "date" else to_number(s)
                x = x.astype("float64")
                seen = x.notna()
                one = (classes == classes.max())[seen]
                a, b = int(one.sum()), int((~one).sum())
                if min(a, b) >= 10 and seen.mean() >= 0.5:
                    auc = (x[seen].rank()[one].sum() - a * (a + 1) / 2) / (a * b)
                    if max(auc, 1 - auc) >= 0.995:
                        found[name] = "this column alone separates the two classes almost perfectly"
    return found


def as_codes(X, facts):
    """A quick numeric copy of train, used only to measure relationships."""
    out = {}
    for name, f in facts.items():
        if f["group"] == "number":
            x = to_number(X[name])
            out[name] = x.fillna(x.median())
        elif f["group"] == "date":
            d = to_date(X[name])
            x = (d - d.min()).dt.total_seconds()
            out[name] = x.fillna(x.median())
        else:
            out[name] = pd.Series(pd.factorize(to_text(X[name]), sort=False)[0], index=X.index, dtype="float64")
    return pd.DataFrame(out, index=X.index)


def small_groups(x, discrete, most):
    """Turn a column into a few groups. Categories keep their most common values."""
    x = np.asarray(x, dtype=float)
    if discrete or len(np.unique(x)) <= most:
        values, counts = np.unique(x, return_counts=True)
        top = values[np.argsort(-counts, kind="stable")[: most - 1 if len(values) > most else most]]
        out = np.full(len(x), len(top))
        for i, v in enumerate(top):
            out[x == v] = i
        return out
    return np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, most + 1)[1:-1])), x)


def works_together(name, groups, target):
    """True when a column matters inside the groups of another column, even if it looks useless alone."""
    others = [n for n in groups if n != name]
    a, t = groups[name], target
    na, nt = a.max() + 1, t.max() + 1
    for other in others:
        o = groups[other]
        no = o.max() + 1
        table = np.bincount(o * na * nt + a * nt + t, minlength=no * na * nt).reshape(no, na, nt).astype(float)
        rows, cols, total = table.sum(2, keepdims=True), table.sum(1, keepdims=True), table.sum((1, 2), keepdims=True)
        expected = rows * cols / np.maximum(total, 1)
        value = float(((table - expected) ** 2 / np.where(expected > 0, expected, 1)).sum())
        free = int((((rows > 0).sum(1) - 1).clip(0).ravel() * ((cols > 0).sum(2) - 1).clip(0).ravel()).sum())
        if free and chi2.sf(value, free) < 0.01 / len(others):
            return True
    return False


def relation_scores(codes, y, facts, task):
    """How much each column tells about the target, and which tell nothing on their own."""
    if y is None or not len(codes.columns):
        return {}, []
    names = list(codes.columns)[:200]
    take = codes[names]
    if len(take) > 5000:
        take = take.sample(5000, random_state=settings.SEED)
    target = y.loc[take.index]
    discrete = np.array([facts[n]["group"] not in ("number", "date") for n in names])
    if task == "classification":
        target = pd.Series(pd.factorize(target.astype(str))[0], index=take.index)
        measure = mutual_info_classif
    else:
        target = pd.to_numeric(target).astype("float64")
        measure = mutual_info_regression
    if len(take) < 20:
        return {n: 0.0 for n in names}, []

    def score(t):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return measure(take.to_numpy(), np.asarray(t), discrete_features=discrete, random_state=settings.SEED)

    real = score(target)
    scores = {n: round(float(v), 5) for n, v in zip(names, real)}
    if len(codes) < 1000:
        return scores, []
    rng = np.random.default_rng(settings.SEED)
    chance = np.max([score(rng.permutation(target.to_numpy())) for _ in range(3)], axis=0)
    silent = []
    for i, n in enumerate(names):
        f = facts[n]
        if real[i] > chance[i] or f["missing"] >= 0.05 or f["unique"] > 50 or f["group"] == "date":
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if discrete[i]:
                p = (
                    chi2_contingency(pd.crosstab(take[n], target))[1]
                    if task == "classification"
                    else f_oneway(*[g.to_numpy() for _, g in target.groupby(take[n]) if len(g) > 1])[1]
                )
            else:
                test = f_classif if task == "classification" else f_regression
                p = float(test(take[[n]].to_numpy(), target)[1][0])
        if math.isfinite(p) and p > 0.05:
            silent.append(n)
    # A column can look useless alone and still matter together with another one.
    order = sorted(range(len(names)), key=lambda i: -real[i])
    near = [names[i] for i in order[:30]] + silent[:30]
    groups = {n: small_groups(take[n], discrete[names.index(n)], 5) for n in dict.fromkeys(near)}
    goal_groups = target.to_numpy() if task == "classification" else small_groups(target, False, 4)
    return scores, [n for n in silent if n in groups and not works_together(n, groups, goal_groups)]


def twin_columns(X, codes, facts, scores):
    """Pairs that carry the same information. The one less related to the target is listed first."""
    pairs = []
    numbers = [n for n, f in facts.items() if f["group"] == "number"][:500]
    if len(numbers) > 1:
        table = X[numbers].apply(to_number)
        if len(table) > 20000:
            table = table.sample(20000, random_state=settings.SEED)
        r = np.abs(table.corr(min_periods=10).to_numpy())
        for i, j in zip(*np.triu_indices(len(numbers), 1)):
            if np.isfinite(r[i, j]) and r[i, j] >= 0.95:
                pairs.append((numbers[i], numbers[j], round(float(r[i, j]), 4)))
    same = {}
    for n, f in facts.items():
        if f["group"] in ("category", "binary") and f["unique"] > 1:
            same.setdefault(codes[n].to_numpy().tobytes(), []).append(n)
    for group in same.values():
        pairs += [(group[0], other, 1.0) for other in group[1:]]
    ordered = []
    for a, b, r in sorted(pairs, key=lambda p: -p[2]):
        rank = lambda n: (scores.get(n, 0.0), -facts[n]["missing"], -list(facts).index(n))
        weak, strong = sorted((a, b), key=rank)
        ordered.append((weak, strong, r))
    return ordered
