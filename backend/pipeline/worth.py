"""A quick test of which columns the predictions need, so a user doesn't leave out a useful one by mistake.

It learns from the training rows only and never changes anything. The user decides.
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from . import settings
from .decisions import as_codes, column_facts, leak_check, relation_scores

MOST_ROWS, FEWEST_ROWS = 5000, 100
SECONDS = 10  # Large files test fewer columns. The ones that the user left out come first.
CLEAR = 0.10  # The error must grow by at least this share, and in every fold.


def fold_errors(codes, y, words, folds, task):
    """The error on rows the model has not seen, once for each fold."""
    if codes.shape[1] == 0:  # Simple guessing
        codes, words = pd.DataFrame({"none": np.zeros(len(codes))}, index=codes.index), {}
    kind = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    model = kind(max_iter=60, early_stopping=False, random_state=settings.SEED, categorical_features=[n in words for n in codes])
    out = []
    for a, b in folds:
        fitted = model.fit(codes.iloc[a], y[a])
        if task == "classification":
            out.append(log_loss(y[b], fitted.predict_proba(codes.iloc[b]), labels=fitted.classes_))
        else:
            out.append(mean_absolute_error(y[b], fitted.predict(codes.iloc[b])))
    return np.array(out)


def useful_columns(X, y, goal, kinds, left_out, skip=(), groups=None):
    """{column: how much the error grows without it}, for columns that clearly help. X and y are the training rows.

    For a column that is left out, this compares the current choice with and without it.
    """
    if goal.task == "clustering" or len(X) < FEWEST_ROWS:
        return {}
    if len(X) > MOST_ROWS:
        X = X.sample(MOST_ROWS, random_state=settings.SEED)
    y = y.loc[X.index]
    facts = {n: column_facts(X[n], kinds[n]) for n in X if n not in skip}
    # A date may be unknown when a prediction is made, and nearly unique words can't be learned from.
    facts = {n: f for n, f in facts.items() if f["group"] in ("number", "binary", "category", "ordinal") and f["unique"] > 1 and not (f["group"] == "category" and f["unique"] > 200)}
    leaks = leak_check(X[list(facts)], y, goal, kinds)
    facts = {n: f for n, f in facts.items() if n not in leaks}
    if not facts:
        return {}
    codes = as_codes(X, facts)
    if goal.task == "classification":
        values = pd.factorize(y.astype(str))[0]
        if np.bincount(values).min() < 5:
            return {}
    else:
        values = pd.to_numeric(y).to_numpy(dtype=float)
    if groups is not None:
        groups = groups.loc[X.index].astype(str)
        if groups.nunique() < 5:
            return {}
        splitter = GroupKFold(5)
    else:
        splitter = (StratifiedKFold if goal.task == "classification" else KFold)(5, shuffle=True, random_state=settings.SEED)
    folds = list(splitter.split(codes, values, groups))
    if goal.task == "classification" and any(len(np.unique(values[a])) <= values.max() for a, _ in folds):
        return {}

    words = {n for n, f in facts.items() if f["group"] != "number"}
    scores = relation_scores(codes, y, facts, goal.task)[0]
    order = sorted(facts, key=lambda n: (n not in left_out, -scores.get(n, 0)))
    used = [n for n in facts if n not in left_out]
    stop_at, found = time.monotonic() + SECONDS, {}
    with warnings.catch_warnings(), threadpool_limits(1):  # Small tables are much faster on one core.
        warnings.simplefilter("ignore")
        now = fold_errors(codes[used], values, words, folds, goal.task)
        for name in order:
            if time.monotonic() > stop_at:
                break
            other = [*used, name] if name in left_out else [n for n in used if n != name]
            result = fold_errors(codes[other], values, words, folds, goal.task)
            with_it, without = (result, now) if name in left_out else (now, result)
            growth = without.mean() / max(with_it.mean(), 1e-12) - 1
            if growth >= CLEAR and (without > with_it).all():
                found[name] = float(growth)
    return found
