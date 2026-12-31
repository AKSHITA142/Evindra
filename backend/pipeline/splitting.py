"""Check the plan and split into train and test without leakage."""

import math
from dataclasses import asdict

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import chi2_contingency
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import settings
from .advice import clean_rule
from .cleaning import apply_merges, prepare, repeated_rows, transform_features, unify_columns
from .helpers import record
from .plan import BINARY_METRICS, METRICS, Result
from .quality import (
    KINDS, NUMERIC, dates, entity_columns, label_conflicts, numeric, quality_report, same_values,
    target_health, type_hint,
)


def validate_plan(base, goal, plan):
    if plan.family not in ("linear", "tree", "unsure") or plan.cost not in (
        "equal",
        "missed",
        "false_alarm",
    ):
        raise ValueError("Unsupported model or error preference.")
    if (
        plan.strategy not in ("random", "stratified", "group", "time")
        or not 0 < plan.test_fraction < 1
    ):
        raise ValueError("Check strategy and test fraction.")
    if plan.metric not in METRICS[goal.task]:
        raise ValueError("The metric does not match the task.")
    if plan.metric in BINARY_METRICS:
        labels = base[goal.target].unique()
        if len(labels) != 2 or plan.positive_label not in labels:
            raise ValueError("This metric requires a positive label from the two classes.")
    if plan.strategy == "stratified" and goal.task != "classification":
        raise ValueError("Only classification supports stratification.")
    if plan.strategy in ("time", "group"):
        if plan.key not in base or plan.key == goal.target:
            raise ValueError("Choose a non-target split column.")
        key = base[plan.key]
        if key.isna().any() or key.nunique() < 2:
            raise ValueError(
                "The split key needs at least two distinct values and no missing values."
            )
    elif plan.key is not None:
        raise ValueError("No key is required for this split.")
    if set(plan.exclude) - set(base) or goal.target in plan.exclude:
        raise ValueError("Invalid exclusions.")
    kept = set(base) - set(plan.exclude) - {goal.target, plan.key}
    if not kept:
        raise ValueError("Keep at least one feature.")
    if set(plan.rules) - kept or set(plan.orders) - kept or set(plan.normalize) - kept:
        raise ValueError("Rules apply to retained features only.")
    for name in kept:
        kind = plan.kinds.get(name)
        if kind not in KINDS:
            raise ValueError(f"Review the type of {name}.")
        clean_rule(plan.rules.get(name, {}), kind)
        if goal.target and same_values(base[name], base[goal.target]):
            raise ValueError(f"{name} is an exact copy of the target. Exclude it.")
    for name, mapping in plan.merges.items():
        if name not in base or not all(
            isinstance(a, str) and isinstance(b, str) for a, b in mapping.items()
        ):
            raise ValueError(f"Invalid spelling changes for {name}.")
    if goal.task == "classification":
        n = len(base)
        k = base[goal.target].nunique()
        test = math.ceil(n * plan.test_fraction)
        if plan.strategy in ("random", "stratified") and min(test, n - test) < k:
            raise ValueError(
                f"Choose a split with at least {k} records on each side for all classes."
            )


def split_positions(frame, goal, plan):
    pos = np.arange(len(frame))
    fraction = plan.test_fraction
    y = frame[goal.target].to_numpy(dtype=str) if goal.task == "classification" else None
    labels = set(y) if y is not None else None

    def complete(a, b):
        return y is None or (set(y[a]) == labels and set(y[b]) == labels)

    if plan.strategy == "time":
        key = dates(frame[plan.key])
        if key.isna().any():
            raise ValueError(
                "Invalid dates in split key. Check date format or choose another column."
            )
        order = np.argsort(key.to_numpy(dtype="datetime64[ns]"), kind="stable")
        times = key.iloc[order].reset_index(drop=True)
        boundaries = np.flatnonzero(times.ne(times.shift()).to_numpy())[1:]
        if not len(boundaries):
            raise ValueError("The parsed dates contain only one timestamp.")
        cut = boundaries[np.argmin(np.abs(boundaries - len(order) * (1 - fraction)))]
        a, b = order[:cut], order[cut:]
        if key.iloc[a].max() >= key.iloc[b].min():
            raise ValueError("Time overlap.")
    elif plan.strategy == "group":
        groups = frame[plan.key].astype(str).to_numpy()
        splitter = GroupShuffleSplit(
            n_splits=20 if y is not None else 1, test_size=fraction, random_state=plan.seed
        )
        for a, b in splitter.split(pos, groups=groups):
            if complete(a, b):
                break
        if set(groups[a]) & set(groups[b]):
            raise ValueError("Group overlap.")
    else:
        strat = y if plan.strategy == "stratified" else None
        a, b = train_test_split(pos, test_size=fraction, random_state=plan.seed, stratify=strat)
        # For very small classes, enforce both-side coverage if the ratio allows it.
        if strat is not None and not complete(a, b):
            codes, classes = pd.factorize(y)
            size = np.bincount(codes)
            if size.min() < 2 or min(len(a), len(b)) < len(classes):
                raise ValueError("Too few records for stratification.")
            need = len(b)
            ideal = size * need / len(pos)
            quota = np.clip(np.floor(ideal).astype(int), 1, size - 1)
            while quota.sum() != need:
                inc = quota.sum() < need
                room = quota < size - 1 if inc else quota > 1
                delta = ideal - quota if inc else quota - ideal
                choices = np.argsort(-np.where(room, delta, -np.inf), kind="stable")[
                    : min(int(room.sum()), abs(int(need - quota.sum())))
                ]
                if not len(choices):
                    raise ValueError("Impossible class allocation.")
                quota[choices] += 1 if inc else -1
            shuffled = np.random.default_rng(plan.seed).permutation(pos)
            rank = pd.Series(codes[shuffled]).groupby(codes[shuffled]).cumcount().to_numpy()
            test = rank < quota[codes[shuffled]]
            a, b = shuffled[~test], shuffled[test]
    if (
        not len(a)
        or not len(b)
        or len(np.unique(np.r_[a, b])) != len(frame)
        or len(a) + len(b) != len(frame)
    ):
        raise ValueError("Split failed the disjoint row check.")
    if not complete(a, b):
        raise ValueError(
            "Some classes are absent on one side of this split. Review the ratio, dates or groups."
        )
    return a, b


def leakage_alerts(X, y, goal, kinds):
    alerts = []
    # These are warnings only. Similarity is not proof of leakage.
    if y is not None:
        labels = numeric(y) if goal.task == "regression" else None
        if goal.task == "classification" and y.nunique() == 2:
            labels = pd.Series(pd.factorize(y)[0], index=y.index, dtype=float)
        for name, s in X.items():
            if labels is not None and kinds[name] in NUMERIC and s.nunique() > 1:
                num = numeric(s)
                if num.count() >= 5 and labels[num.notna()].nunique() > 1:
                    r = num.corr(labels)
                    if np.isfinite(r) and abs(r) >= 0.98:
                        alerts.append(
                            {
                                "column": name,
                                "reason": "near-perfect target correlation",
                                "r": round(float(r), 5),
                            }
                        )
            if goal.task == "classification" and 1 < s.nunique() <= len(s) // 5:
                pairs = pd.DataFrame({"x": s.astype("string"), "y": y}).dropna()
                if (
                    len(pairs) >= 0.8 * len(X)
                    and pairs.y.nunique() > 1
                    and pairs.groupby("x").y.nunique().max() == 1
                ):
                    alerts.append(
                        {"column": name, "reason": "each observed value maps to just one class"}
                    )
    return alerts


def blank_target_groups(data, goal, kinds):
    """Find groups whose target is blank far more often than elsewhere. A message only, no data changes."""
    if goal.target is None:
        return []
    data = data.dropna(how="all")
    blank = data[goal.target].isna()
    if min(blank.sum(), (~blank).sum()) < 10:
        return []
    if settings.UNIFY_TEXT:
        data, _ = unify_columns(data, goal)
    tests = []
    for name, s in data.items():
        kind = kinds.get(name)
        if name == goal.target or kind in ("id", "text", "metadata", "empty"):
            continue
        if kind == "date" or (kind in NUMERIC and s.nunique() > 10):
            x = dates(s) if kind == "date" else numeric(s)
            if x.nunique() < 4:
                continue
            bins = pd.qcut(x, 4, duplicates="drop")
            show = (lambda v: f"{v:%Y-%m-%d}") if kind == "date" else (lambda v: f"{v:g}")
            names = {b: f"from {show(x[bins == b].min())} to {show(x[bins == b].max())}" for b in bins.cat.categories}
            group = bins.astype(object).map(names)
        elif s.nunique() <= 50:
            group = s.astype("string").astype(object)
        else:
            continue
        group = group.where(s.notna(), "(blank)")
        size = group.map(group.value_counts())
        keep = size >= 20
        if group[keep].nunique() < 2:
            continue
        table = pd.crosstab(group[keep], blank[keep])
        if table.shape[1] == 2:
            share = table[True] / table.sum(axis=1)
            tests.append((name, share.idxmax(), float(share.max()), float(share.min()), int(table.loc[share.idxmax(), True]), chi2_contingency(table)[1]))
    found = [
        {"column": c, "group": str(g), "blank_share": round(high, 4), "lowest_share": round(low, 4), "blank_rows": k}
        for c, g, high, low, k, p in tests
        if high - low >= 0.20 and p < 0.01 / len(tests)
    ]
    return sorted(found, key=lambda f: f["lowest_share"] - f["blank_share"])[:3]


def blank_target_messages(found, target):
    return [
        f"{target} is blank for {f['blank_share']:.0%} of the rows where {f['column']} is {f['group']}, but only {f['lowest_share']:.0%} in another group. "
        "Those rows cannot be used, so results may be less reliable for that group."
        for f in found
    ]


def train_inspection(X, y, goal, kinds):
    report = quality_report(X, kinds=kinds)
    report["target_warnings"] = leakage_alerts(X, y, goal, kinds)
    report["over_60_pct_missing"] = [c for c in X if X[c].isna().mean() > 0.6]
    return report


def split_prepared(data, base, counts, goal, plan, raw, events):
    base = apply_merges(base, plan.merges)
    validate_plan(base, goal, plan)
    X, changes = transform_features(base, goal, plan)
    # Keep original row identity. Only remove whole-record duplicates after approved edits.
    combined = base.copy(deep=False)
    for c in X:
        combined[c] = X[c]
    keep = ~combined.duplicated()
    counts = dict(counts, duplicates_after_rules=int((~keep).sum()), repeats_removed=0)
    if plan.drop_repeats:
        repeats = repeated_rows(combined, goal, plan) & keep
        counts["repeats_removed"] = int(repeats.sum())
        keep &= ~repeats
    X = X.loc[keep]
    frame = base.loc[keep]
    if len(frame) < 2 or not X.notna().any().any():
        raise ValueError("No usable data left. Review rules or exclusions.")
    validate_plan(frame, goal, plan)
    a, b = split_positions(frame, goal, plan)
    y = frame[goal.target] if goal.target else None
    train = X.iloc[a].copy()
    test = X.iloc[b].copy()
    y_train = None if y is None else y.iloc[a].copy()
    y_test = None if y is None else y.iloc[b].copy()
    if y is not None and (
        not train.index.equals(y_train.index) or not test.index.equals(y_test.index)
    ):
        raise ValueError("Target alignment error.")
    if train.index.intersection(test.index).size:
        raise ValueError("Duplicate indices across splits.")
    keys = frame[plan.key].copy() if plan.key else None
    if plan.strategy == "time":
        keys = dates(keys)
    # Distinct observations can share features. Report the overlap without deleting them.
    hashes = pd.util.hash_pandas_object(X, index=False)
    overlap = int(hashes.iloc[b].isin(hashes.iloc[a]).sum())
    # The same person or object on both sides makes scores look better than they are.
    shared = {}
    for name in entity_columns(frame, plan.kinds, goal.target):
        both = set(frame[name].iloc[a].dropna()) & set(frame[name].iloc[b].dropna())
        if both:
            shared[name] = len(both)
    training = train_inspection(train, y_train, goal, plan.kinds)
    record(
        events,
        "split",
        train=len(a),
        test=len(b),
        test_rows_matching_training_features=overlap,
        domain_changes=changes,
    )
    manifest = {
        "source": data.attrs.get("source", {}),
        "goal": asdict(goal),
        "plan": asdict(plan),
        "counts": counts,
        "features": list(X),
        "changes": changes,
        "target_health": target_health(frame, goal),
        "train_rows": len(a),
        "test_rows": len(b),
        "actual_test_pct": round(100 * len(b) / len(frame), 3),
        "matching_feature_rows": overlap,
        "shared_across_split": shared,
        "disputed_records": label_conflicts(frame, goal, plan.kinds),
        "history": list(events),
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    return Result(train, test, y_train, y_test, manifest, raw, training, keys)


def kinds_after_cleaning(schema, base):
    """Refresh type hints, since unified spellings can turn many labels into two."""
    return {**schema, **{n: type_hint(s) for n, s in base.items()}}


def run_pipeline(data, goal, plan):
    """Non-interactive path for confirmed Goal and Plan objects."""
    base, counts = prepare(data, goal)
    kinds = kinds_after_cleaning({n: type_hint(s) for n, s in data.items()}, base)
    raw = quality_report(data, goal, kinds)
    raw["blank_target_groups"] = blank_target_groups(data, goal, kinds)
    if not plan.kinds:
        plan.kinds = kinds
    # Columns already removed for being mostly empty need no exclusion.
    plan.exclude = tuple(
        n for n in plan.exclude if n not in counts["mostly_empty_columns_removed"]
    )
    return split_prepared(
        data, base, counts, goal, plan, raw, [{"action": "caller supplied confirmed decisions"}]
    )
