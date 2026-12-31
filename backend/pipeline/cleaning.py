"""Cleaning before the split. Nothing here learns from the data."""

import pandas as pd

from . import settings
from .advice import clean_rule
from .plan import METRICS
from .quality import NUMERIC, dates, numeric, tokens, type_hint


def unify_text(s):
    """Map values that differ only in letter case or spacing to their most common spelling."""
    counts = s.dropna().value_counts()
    best = {}
    for value in counts.index:  # most common first
        best.setdefault(" ".join(value.casefold().split()), value)
    mapping = {v: best[" ".join(v.casefold().split())] for v in counts.index}
    changed = {v: k for v, k in mapping.items() if v != k}
    if not changed:
        return s, 0
    return s.replace(changed), int(s.isin(list(changed)).sum())


def unify_columns(data, goal):
    """Unify categories and a classification target. Codes and identifiers stay as written."""
    out = data.copy(deep=False)
    changed = {}
    for name, s in data.items():
        is_target = name == goal.target
        if is_target and goal.task != "classification":
            continue
        if not is_target and (
            tokens(name) & {"code", "sku", "hash", "key"}
            or type_hint(s) not in ("nominal", "binary")
            or s.nunique() > 0.8 * s.count()
        ):
            continue
        fixed, count = unify_text(s)
        if count:
            out[name] = fixed
            changed[name] = count
    return out, changed


def one_typo_apart(a, b):
    """True when two values differ by one letter in one word of at least four letters."""
    x, y = a.casefold().split(), b.casefold().split()
    if len(x) != len(y) or any(c.isdigit() for c in a + b):
        return False
    different = [(p, q) for p, q in zip(x, y) if p != q]
    if len(different) != 1 or min(map(len, different[0])) < 4:
        return False
    p, q = sorted(different[0], key=len)
    if len(q) - len(p) > 1:
        return False
    if len(p) == len(q):
        gaps = [i for i in range(len(p)) if p[i] != q[i]]
        swapped = len(gaps) == 2 and gaps[1] == gaps[0] + 1 and p[gaps[0]] == q[gaps[1]] and p[gaps[1]] == q[gaps[0]]
        return len(gaps) == 1 or swapped
    return any(q[:i] + q[i + 1 :] == p for i in range(len(q)))


def spelling_suggestions(base, kinds, goal):
    """Suggest likely spelling variants. Nothing merges without the user's approval."""
    found = {}
    for name, s in base.items():
        if name == goal.target and goal.task != "classification":
            continue
        if kinds[name] not in ("nominal", "binary"):
            continue
        counts = s.dropna().astype("string").value_counts()
        if len(counts) > 300:
            continue
        merges = {}
        values = list(counts.index)
        for i, rare in enumerate(values):
            for common in values[:i]:
                if common not in merges and one_typo_apart(common, rare):
                    merges[rare] = common
                    break
        if merges:
            found[name] = merges
    return found


def apply_merges(base, merges):
    if not merges:
        return base
    base = base.copy(deep=False)
    for name, mapping in merges.items():
        if name not in base:
            raise ValueError(f"Spelling changes refer to a missing column {name}.")
        base[name] = base[name].replace(mapping)
    return base


def repeated_rows(base, goal, plan):
    """Rows that repeat an earlier row in everything except identifiers and excluded columns."""
    ignore = {n for n in base if plan.kinds.get(n) in ("id", "metadata")} | set(plan.exclude)
    subset = [n for n in base if n not in ignore or n in (goal.target, plan.key)]
    return base.duplicated(subset=subset) if subset else pd.Series(False, index=base.index)


def prepare(data, goal):
    if goal.task not in METRICS:
        raise ValueError("Unknown task.")
    if len(data) > settings.MAX_ROWS or not data.index.is_unique or not data.columns.is_unique:
        raise ValueError("Check row limit, column headings and record indices.")
    if (goal.task == "clustering") != (goal.target is None) or (
        goal.target is not None and goal.target not in data
    ):
        raise ValueError(
            "Select an existing supervised target or choose clustering without a target."
        )
    unified = {}
    if settings.UNIFY_TEXT:
        data, unified = unify_columns(data, goal)
    empty = data.isna().all(axis=1)
    base = data.loc[~empty].drop_duplicates().copy()
    counts = {
        "input_rows": len(data),
        "empty_rows_removed": int(empty.sum()),
        "duplicates_removed": int((~empty).sum() - len(base)),
        "missing_target_removed": 0,
        "spellings_unified": unified,
        "mostly_empty_columns_removed": [],
    }
    if goal.target is not None:
        col = goal.target
        counts["missing_target_removed"] = int(base[col].isna().sum())
        base = base.dropna(subset=[col]).copy()
        if goal.task == "regression":
            y = numeric(base[col])
            if y.isna().any():
                raise ValueError(
                    f"{int(y.isna().sum())} nonnumeric or infinite labels. Correct these or choose another task."
                )
            base[col] = y
        if base[col].nunique() < 2:
            raise ValueError("The target must have at least two distinct values.")
        if goal.task == "classification" and base[col].value_counts().min() < 2:
            raise ValueError(
                "A class has fewer than two rows. Both splits need that class. Check the target or obtain more records."
            )
    if len(base) < 2:
        raise ValueError("Fewer than two usable rows remain.")
    sparse = [n for n in base if n != goal.target and base[n].isna().mean() > settings.MAX_EMPTY_SHARE]
    counts["mostly_empty_columns_removed"] = sparse
    base = base.drop(columns=sparse)
    if not set(base) - {goal.target}:
        raise ValueError("Every feature is mostly empty. Nothing is left to learn from.")
    return base, counts


def coerce_feature(s, kind, rule, cutoff, order=None, normalize=False):
    rule = clean_rule(rule, kind)
    if kind in NUMERIC:
        if s.dropna().astype("string").str.fullmatch(r"[+-]?\d{16,}").any():
            raise ValueError(
                f"{s.name} has long numeric codes. Keep them nominal to preserve precision."
            )
        x = numeric(s)
        if kind == "discrete":
            x = x.where(x % 1 == 0)
        typed_missing = int(x.isna().sum() - s.isna().sum())
        if "above" in rule:
            x = x.where(x > rule["above"])
        if "min" in rule:
            x = x.where(x >= rule["min"])
        if "max" in rule:
            x = x.where(x <= rule["max"])
        if rule.get("integer"):
            x = x.where(x % 1 == 0)
        if kind == "discrete":
            if x.abs().max(skipna=True) > 2**53:
                raise ValueError(f"{s.name} exceeds safe integer precision. Use nominal.")
            x = x.astype("Int64")
    elif kind == "date":
        x = dates(s)
        typed_missing = int(x.isna().sum() - s.isna().sum())
        if rule.get("not_future"):
            x = x.where(x <= pd.Timestamp(cutoff))
    else:
        x = s.astype("string")
        typed_missing = 0
        if normalize:
            x = x.str.casefold().str.replace(r"\s+", " ", regex=True)
        if kind == "ordinal":
            if not order or len(set(order)) != len(order) or not set(x.dropna()) <= set(order):
                raise ValueError(f"Provide all distinct ordered levels of {s.name}.")
            x = pd.Series(
                pd.Categorical(x, categories=order, ordered=True), index=s.index, name=s.name
            )
    additional = int(x.isna().sum() - s.isna().sum() - typed_missing)
    return x, {"invalid_type": typed_missing, "invalid_domain": additional}


def transform_features(base, goal, plan, preview=False):
    blocked = {goal.target, plan.key, *plan.exclude}
    info = {}
    out = {}
    for name, s in base.items():
        if name in blocked:
            continue
        kind = plan.kinds[name]
        x, detail = coerce_feature(
            s,
            kind,
            plan.rules.get(name, {}),
            plan.date_cutoff,
            plan.orders.get(name),
            name in plan.normalize,
        )
        if x.isna().all() and s.notna().any():
            raise ValueError(
                f"The settings erase all values in {name}. Edit the type, rule or exclusions."
            )
        if detail["invalid_type"] or detail["invalid_domain"]:
            info[name] = detail
        if not preview:
            out[name] = x
    return (None if preview else pd.DataFrame(out, index=base.index)), info
