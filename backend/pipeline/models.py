"""Box 3, part 1. The candidate models, their scores and the folds."""

import math
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import Birch, BisectingKMeans, KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, davies_bouldin_score, f1_score,
    fbeta_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
    roc_auc_score, silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR

try:
    import xgboost  # Optional. Colab has it. Without it, one candidate model fewer is compared.
except Exception:
    xgboost = None

from . import settings

CV_ROWS = 25_000  # Larger train sets are compared on a sample. The final models use every train row.
CV_CELLS = 8_000_000  # Keeps memory bounded on very wide tables.
FOLDS = 5
MIN_RECALL = 0.10  # A model ranked by precision must still find at least this share of the positives.
LOWER_IS_BETTER = {"mae", "rmse", "davies_bouldin"}
# Allowed values for tuning. log and number are ranges, whole is a range of whole numbers, pick is a list.
FOREST = {
    "n_estimators": ("whole", 100, 500), "max_depth": ("whole", 3, 30), "min_samples_leaf": ("whole", 1, 30),
    "max_features": ("number", 0.1, 1.0),
}
# One row per predefined model. Slow models have a row limit, and a small neural network needs enough data.
MODELS = {
    "linear": dict(version="linear", ranges={"strength": ("log", 0.001, 1000)}, start={"strength": 1.0}, weights=True),
    "knn": dict(version="linear", ranges={"n_neighbors": ("whole", 1, 60), "vote": ("pick", "uniform", "distance")}, start={"n_neighbors": 15, "vote": "distance"}, most=50_000),
    "boosting": dict(
        version="tree", weights=True, start={"learning_rate": 0.1, "rounds": 100},
        ranges={"learning_rate": ("log", 0.01, 0.3), "rounds": ("whole", 50, 500), "leaves": ("whole", 4, 63), "min_samples_leaf": ("whole", 5, 100), "l2": ("number", 0, 10)},
    ),
    "xgboost": dict(
        version="tree", weights=True, start={"learning_rate": 0.1, "rounds": 150, "max_depth": 5},
        ranges={"learning_rate": ("log", 0.01, 0.3), "rounds": ("whole", 50, 500), "max_depth": ("whole", 2, 10), "min_child_weight": ("number", 1, 20), "subsample": ("number", 0.5, 1), "columns": ("number", 0.3, 1), "l2": ("number", 0.1, 10)},
    ),
    "random_forest": dict(version="tree", ranges=FOREST, start={"n_estimators": 200}, weights=True),
    "extra_trees": dict(version="tree", ranges=FOREST, start={"n_estimators": 200}, weights=True),
    "svm": dict(version="linear", ranges={"C": ("log", 0.01, 100), "gamma": ("log", 0.0001, 1)}, start={"C": 1.0}, weights=True, most=10_000),
    "neural_network": dict(version="linear", ranges={"neurons": ("whole", 8, 128), "alpha": ("log", 0.000001, 1), "learning_rate": ("log", 0.0001, 0.01)}, start={"neurons": 32, "alpha": 0.001}, least=500, most=50_000),
}
GROUPINGS = {
    "kmeans": dict(version="linear", ranges={"n_clusters": ("whole", 2, 15)}, start={}),
    "bisecting_kmeans": dict(version="linear", ranges={"n_clusters": ("whole", 2, 15)}, start={}),
    "gaussian_mixture": dict(version="linear", ranges={"n_clusters": ("whole", 2, 15), "shape": ("pick", "full", "diag")}, start={"shape": "diag"}),
    "birch": dict(version="linear", ranges={"n_clusters": ("whole", 2, 15), "threshold": ("number", 0.1, 2)}, start={"threshold": 0.5}, most=50_000),
}
MODEL_NAMES = {
    "linear": "Linear model", "knn": "Nearest neighbours", "boosting": "Gradient boosting", "xgboost": "XGBoost",
    "random_forest": "Random forest", "extra_trees": "Extra trees", "svm": "Support vector machine",
    "neural_network": "Small neural network", "kmeans": "K-means", "bisecting_kmeans": "Bisecting k-means",
    "gaussian_mixture": "Gaussian mixture", "birch": "Birch",
}


def build_model(name, p, task, rows):
    cls = task == "classification"
    p = dict(p)
    if name == "linear":
        # strength is the penalty. A larger value gives a simpler model.
        return LogisticRegression(C=1 / p["strength"], max_iter=1000) if cls else Ridge(alpha=p["strength"])
    if name == "knn":
        kind = KNeighborsClassifier if cls else KNeighborsRegressor
        return kind(n_neighbors=max(1, min(p["n_neighbors"], rows)), weights=p["vote"])
    if name == "svm":
        extra = {"C": p["C"], "gamma": p.get("gamma", "scale"), "cache_size": 500}
        return SVC(**extra) if cls else SVR(**extra)
    if name == "neural_network":
        kind = MLPClassifier if cls else MLPRegressor
        return kind(
            hidden_layer_sizes=(p["neurons"],), alpha=p["alpha"], learning_rate_init=p.get("learning_rate", 0.001),
            max_iter=200, random_state=settings.SEED,
        )
    if name in ("random_forest", "extra_trees"):
        kind = {
            ("random_forest", True): RandomForestClassifier, ("random_forest", False): RandomForestRegressor,
            ("extra_trees", True): ExtraTreesClassifier, ("extra_trees", False): ExtraTreesRegressor,
        }[name, cls]
        extra = {k: v for k, v in p.items() if k in FOREST}
        if rows > 50_000:  # Each tree sees 50,000 rows, which keeps large files fast.
            extra.update(bootstrap=True, max_samples=50_000)
        return kind(**extra, n_jobs=-1, random_state=settings.SEED)
    if name == "boosting":
        kind = HistGradientBoostingClassifier if cls else HistGradientBoostingRegressor
        return kind(
            learning_rate=p["learning_rate"], max_iter=p["rounds"], max_leaf_nodes=p.get("leaves", 31),
            min_samples_leaf=p.get("min_samples_leaf", 20), l2_regularization=p.get("l2", 0), early_stopping=False, random_state=settings.SEED,
        )
    if name == "xgboost":
        kind = xgboost.XGBClassifier if cls else xgboost.XGBRegressor
        return kind(
            learning_rate=p["learning_rate"], n_estimators=p["rounds"], max_depth=p["max_depth"],
            min_child_weight=p.get("min_child_weight", 1), subsample=p.get("subsample", 1), colsample_bytree=p.get("columns", 1),
            reg_lambda=p.get("l2", 1), tree_method="hist", n_jobs=-1, random_state=settings.SEED, verbosity=0,
        )
    k = p["n_clusters"]
    return {
        "kmeans": lambda: KMeans(k, n_init=5, random_state=settings.SEED),
        "bisecting_kmeans": lambda: BisectingKMeans(k, random_state=settings.SEED),
        "gaussian_mixture": lambda: GaussianMixture(k, covariance_type=p["shape"], reg_covar=0.001, random_state=settings.SEED),
        "birch": lambda: Birch(n_clusters=k, threshold=p["threshold"]),
    }[name]()


class Learner:
    """One model with its settings. Handles class weights, the scale of the target and unseen classes."""

    def __init__(self, name, params, task):
        self.name, self.params, self.task = name, dict(params), task

    def fit(self, X, y=None):
        self.model_ = build_model(self.name, self.params, self.task, len(X))
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            if self.task == "clustering":
                self.model_.fit(X)
                return self
            if self.task == "classification":
                self.classes_, codes = np.unique(y, return_inverse=True)
                if len(self.classes_) < 2:
                    raise ValueError("only one class in this part of train")
                extra = {}
                if self.params.get("class_weights") == "balanced":
                    extra["sample_weight"] = (len(codes) / (len(self.classes_) * np.bincount(codes)))[codes]
                self.model_.fit(X, codes, **extra)
                return self
            t = np.log1p(y) if self.params.get("target") == "log" else np.asarray(y, dtype=float)
            self.limits_ = (t.min() - t.std(), t.max() + t.std())
            # Neural networks and support vectors need a target of normal size.
            self.middle_, self.size_ = float(t.mean()), float(t.std()) or 1.0
            self.model_.fit(X, (t - self.middle_) / self.size_)
        return self

    def predict(self, X):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            out = self.model_.predict(X)
        if self.task == "clustering":
            return out
        if self.task == "classification":
            return self.classes_[np.asarray(out, dtype=int)]
        t = np.asarray(out, dtype=float).ravel() * self.size_ + self.middle_
        return np.expm1(np.clip(t, *self.limits_)) if self.params.get("target") == "log" else t

    def margin(self, X, positive):
        """How strongly the model leans to the positive class. Used by roc_auc and average_precision."""
        if self.task != "classification" or len(self.classes_) != 2:
            return None
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            if hasattr(self.model_, "predict_proba"):
                lean = self.model_.predict_proba(X)[:, 1]
            else:
                lean = self.model_.decision_function(X)
        return lean if self.classes_[1] == positive else -lean


class ReadyModel:
    """The recommended model with its preprocessing. predict takes the columns of train.csv."""

    def __init__(self, pipeline, learner, labels=None):
        self.pipeline, self.learner, self.labels = pipeline, learner, labels

    def predict(self, X):
        out = self.learner.predict(self.pipeline.transform(X).to_numpy(dtype=float))
        return np.array([self.labels[int(v)] for v in out], dtype=object) if self.labels else out


def score_all(task, X, y, pred, margin=None, positive=None):
    """Every metric that this data allows. A metric that cannot be measured is left out."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if task == "clustering":
            take = np.random.default_rng(settings.SEED).permutation(len(X))[:3000]
            X, pred = X[take], pred[take]
            if not 1 < len(np.unique(pred)) < len(X):
                return {"silhouette": -1.0}
            return {"silhouette": float(silhouette_score(X, pred)), "davies_bouldin": float(davies_bouldin_score(X, pred))}
        if task == "regression":
            out = {"mae": float(mean_absolute_error(y, pred)), "rmse": float(mean_squared_error(y, pred) ** 0.5)}
            if len(y) > 1 and np.ptp(y) > 0:
                out["r2"] = float(r2_score(y, pred))
            return out
        out = {
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(accuracy_score(y, pred)),
        }
        if positive is not None and (y == positive).any():
            t, p = y == positive, pred == positive
            out["recall"] = float(recall_score(t, p, zero_division=0))
            out["precision"] = float(precision_score(t, p, zero_division=0))
            out["f2"] = float(fbeta_score(t, p, beta=2, zero_division=0))
            out["f0_5"] = float(fbeta_score(t, p, beta=0.5, zero_division=0))
            if margin is not None and not t.all():
                out["roc_auc"] = float(roc_auc_score(t, margin))
                out["average_precision"] = float(average_precision_score(t, margin))
        return out


def baseline_scores(task, X, y, X_new, y_new, positive=None):
    """The best result without a real model, for each metric. A model has to beat this."""
    if task == "clustering":
        # Groups found after the link between the columns was destroyed.
        rng = np.random.default_rng(settings.SEED)
        mixed, mixed_new = (np.column_stack([rng.permutation(c) for c in part.T]) for part in (X, X_new))
        return score_all(task, mixed_new, None, Learner("kmeans", {"n_clusters": 3}, task).fit(mixed).predict(mixed_new))
    if task == "regression":
        tries = [score_all(task, None, y_new, np.full(len(y_new), v)) for v in (np.mean(y), np.median(y))]
    else:
        values, counts = np.unique(y, return_counts=True)
        guesses = values if positive is not None else values[[counts.argmax()]]
        tries = [score_all(task, None, y_new, np.full(len(y_new), v), np.zeros(len(y_new)), positive) for v in guesses]
    out = {m: (min if m in LOWER_IS_BETTER else max)(t[m] for t in tries if m in t) for m in set().union(*tries)}
    if "recall" in out:  # Calling everything positive finds all of them, so compare with random guessing.
        out["recall"] = float(np.mean(y == positive))
    return out


def likely_positive(labels, counts):
    """The class people usually want to find. Otherwise the rarer one."""
    usual = {"yes", "y", "true", "t", "1", "1.0", "positive", "pos"}
    named = [v for v in labels if str(v).strip().casefold() in usual]
    return named[0] if len(named) == 1 else min(labels, key=lambda v: (counts[v], str(v)))


def make_folds(plan, y, keys, rows, task):
    """Split train again in the same way as the train/test split, so the scores stay honest."""
    if rows < 10:
        raise ValueError("Fewer than 10 train rows. That is too little to compare models.")
    everything = np.arange(rows)
    if plan["strategy"] == "time":
        order = np.argsort(keys, kind="stable")
        starts = np.flatnonzero(np.r_[True, keys[order][1:] != keys[order][:-1]])
        cuts = sorted({int(starts[np.argmin(np.abs(starts - rows * i / (FOLDS + 1)))]) for i in range(1, FOLDS + 1)} - {0})
        folds = [(order[:a], order[a:b]) for a, b in zip(cuts, [*cuts[1:], rows])]
        return folds, "each part is predicted from earlier rows only"
    if plan["strategy"] == "group":
        parts = min(FOLDS, len(np.unique(keys)))
        if parts < 2:
            raise ValueError("Only one group in train, so models cannot be compared.")
        maker = StratifiedGroupKFold(parts, shuffle=True, random_state=settings.SEED) if task == "classification" else GroupKFold(parts)
        return list(maker.split(everything, y, keys)), "a group is never on both sides"
    if task == "classification":
        parts = min(FOLDS, max(2, int(np.unique(y, return_counts=True)[1].min())))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # A class with one row cannot be in every part.
            return list(StratifiedKFold(parts, shuffle=True, random_state=settings.SEED).split(everything, y)), "every part has a similar class mix"
    return list(KFold(FOLDS, shuffle=True, random_state=settings.SEED).split(everything)), "random parts"


def sample_train(rows, columns, y, keys, plan, task):
    """Positions used to compare models. Whole groups stay together."""
    most = int(min(CV_ROWS, max(1000, CV_CELLS // max(1, columns))))
    if rows <= most:
        return np.arange(rows)
    rng = np.random.default_rng(settings.SEED)
    if plan["strategy"] == "group":
        codes = pd.factorize(keys)[0]
        order = rng.permutation(codes.max() + 1)
        size = np.bincount(codes)[order].cumsum()
        chosen = order[: max(2, int(np.searchsorted(size, most, side="right")))]
        return np.flatnonzero(np.isin(codes, chosen))
    if task == "classification" and np.unique(y, return_counts=True)[1].min() >= 2 and len(np.unique(y)) < most // 2:
        return np.sort(train_test_split(np.arange(rows), train_size=most, stratify=y, random_state=settings.SEED)[0])
    return np.sort(rng.choice(rows, most, replace=False))


def prepare_folds(result, take, y, keys, plan, task, versions):
    """Fit the box 2 steps again inside every fold, so no fold sees its own answers."""
    folds, how = make_folds(plan, None if y is None else y[take], None if keys is None else keys[take], len(take), task)
    X = result.X_train.iloc[take]
    out = []
    for a, b in folds:
        part = {"y": None if y is None else y[take][a], "y_new": None if y is None else y[take][b]}
        try:
            for v in versions:
                pipe = clone(result.ready["versions"][v]["pipeline"])
                part[v] = (pipe.fit_transform(X.iloc[a]).to_numpy(dtype=float), pipe.transform(X.iloc[b]).to_numpy(dtype=float))
        except ValueError:
            continue  # For example, nothing varies in a very small part.
        if task == "classification" and len(np.unique(part["y"])) < 2:
            continue
        out.append(part)
    if len(out) < 2:
        if task == "classification" and np.unique(y, return_counts=True)[1].min() < 2:
            raise ValueError("One class has a single train row. Models need at least two rows of every class to be compared. Collect more examples of it.")
        raise ValueError("Train is too small or too uniform to compare models.")
    return out, how


def signed(metric, value):
    """Turn a score around if needed, so that higher is always better."""
    return -np.asarray(value, dtype=float) if metric in LOWER_IS_BETTER else np.asarray(value, dtype=float)


def clearly_better(metric, a, b):
    """True when a beats b by more than the folds normally vary."""
    d = signed(metric, a) - signed(metric, b)
    d = d[np.isfinite(d)]
    return bool(len(d) >= 2 and d.mean() > 1e-9 and d.mean() >= 2 * d.std(ddof=1) / math.sqrt(len(d)))
