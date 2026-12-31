"""Box 2, part 2. Fit the decided steps on train, then apply them to test."""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import yeojohnson, yeojohnson_normmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from . import live, settings
from .chatgpt import ai_object
from .decisions import (
    Decisions, SMALL_TRAIN, as_codes, column_facts, few_values, leak_check, number_shape,
    relation_scores, to_date, to_number, to_text, twin_columns,
)
from .helpers import record, short
from .plan import Goal
from .prompts import ask, select_many
from .quality import tokens


def unique_name(name, taken):
    new, i = name, 2
    while new in taken:
        new, i = f"{name}_{i}", i + 1
    taken.add(new)
    return new


class DropColumns(BaseEstimator, TransformerMixin):
    """Step 1. Keep only the chosen source columns, in a fixed order."""

    def __init__(self, keep):
        self.keep = keep

    def fit(self, X, y=None):
        self.columns_ = [n for n in X.columns if n in set(self.keep)]
        return self

    def transform(self, X):
        absent = [n for n in self.columns_ if n not in X]
        if absent:
            raise ValueError("Missing input columns " + ", ".join(absent))
        return X[self.columns_]

    def describe(self):
        return [f"Uses {len(self.columns_)} source columns: " + ", ".join(self.columns_)]


class BuildFeatures(BaseEstimator, TransformerMixin):
    """Steps 2 to 6. Dates, blanks, outliers, encoding and new features, all learned from train."""

    def __init__(self, plan, extras=(), version="tree", cutoff=None):
        self.plan = plan
        self.extras = extras
        self.version = version
        self.cutoff = cutoff

    # --- learning
    def _fit_shape(self, x, action):
        """Learn an outlier or skew treatment, then limit the few values that are still far away."""
        how = self._fit_action(x, action)
        if how["action"] in ("log", "yeo_johnson"):
            made = self._shape(x, how)
            q1, q3 = made.quantile([0.25, 0.75])
            low, high = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
            if q3 > q1 and 0 < ((made < low) | (made > high)).mean() <= 0.01:
                how["limits"] = (float(low), float(high))
        return how

    def _fit_action(self, x, action):
        if self.version != "linear" or action == "keep" or x.nunique() < 3:
            return {"action": "keep"}
        if action == "cap":
            q1, q3 = x.quantile([0.25, 0.75])
            if q3 <= q1:
                return {"action": "keep"}
            return {"action": "cap", "low": float(q1 - 1.5 * (q3 - q1)), "high": float(q3 + 1.5 * (q3 - q1))}
        if action == "log" and x.min() >= 0:
            return {"action": "log"}
        middle, spread = float(x.median()), float(x.std())
        if not math.isfinite(spread) or spread <= 0:
            return {"action": "keep"}
        z = (x - middle) / spread
        if len(z) > 20000:
            z = z.sample(20000, random_state=settings.SEED)
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                power = float(yeojohnson_normmax(z.to_numpy()))
                made = yeojohnson(z.to_numpy(), lmbda=power)
            if not (math.isfinite(power) and abs(power) <= 5 and np.isfinite(made).all() and np.std(made) > 1e-8):
                raise ValueError
        except Exception:
            return self._fit_action(x, "cap")
        return {
            "action": "yeo_johnson", "middle": middle, "spread": spread, "power": power,
            "low": float(x.min()), "high": float(x.max()),
        }

    @staticmethod
    def _shape(x, how):
        if how["action"] == "cap":
            return x.clip(how["low"], how["high"])
        if how["action"] == "log":
            return np.log1p(x.clip(lower=0)).clip(*how.get("limits", (None, None)))
        if how["action"] == "yeo_johnson":
            z = (x.clip(how["low"], how["high"]) - how["middle"]) / how["spread"]
            made = pd.Series(yeojohnson(z.to_numpy(dtype=float), lmbda=how["power"]), index=x.index)
            return made.clip(*how.get("limits", (None, None)))
        return x

    def _fit_number(self, X, name, how):
        x = to_number(X[name])
        fill = how["blanks"].replace("_flag", "")
        middle = float(x.median()) if x.notna().any() else 0.0
        got = {"type": "number", "flag": how["blanks"].endswith("_flag"), "fill": middle, "how": fill}
        if fill == "flag_only":
            return {"type": "flag"}
        if fill == "mean":
            got["fill"] = float(x.mean())
        elif fill == "zero":
            got["fill"] = 0.0
        elif fill == "knn" and how.get("related") and x.notna().sum() >= 20:
            near = [n for n in how["related"] if n in X]
            table = X[near].apply(to_number)
            mid, dev = table.median(), table.std().replace(0, 1).fillna(1)
            model = KNeighborsRegressor(n_neighbors=5).fit(((table.fillna(mid) - mid) / dev)[x.notna()], x[x.notna()])
            got["knn"] = {"near": near, "mid": mid, "dev": dev, "model": model}
        got["shape"] = self._fit_shape(self._fill_number(X, name, got), how["outliers"])
        return got

    @staticmethod
    def _fill_number(X, name, got):
        x = to_number(X[name])
        blank = x.isna()
        if got.get("knn") and blank.any():
            k = got["knn"]
            table = X.loc[blank, k["near"]].apply(to_number)
            x = x.copy()
            x[blank] = k["model"].predict((table.fillna(k["mid"]) - k["mid"]) / k["dev"])
        return x.fillna(got["fill"])

    def _fit_category(self, s, how):
        if how["blanks"] == "flag_only":
            return {"type": "flag"}
        t = to_text(s)
        counts = t.value_counts()
        # Sort ties by name, so the result never depends on row order.
        counts = counts.loc[sorted(counts.index, key=lambda v: (-counts[v], v))]
        got = {
            "flag": how["blanks"].endswith("_flag"),
            "fill": "Unknown" if how["blanks"] == "unknown" else counts.index[0],
        }
        kind = how["encoding"]
        if kind == "binary":
            levels = list(counts.index)
            try:
                levels = sorted(levels, key=float)
            except ValueError:
                levels = sorted(levels)
            return {**got, "type": "binary", "one": levels[-1], "levels": levels}
        if kind == "ordinal":
            order = [str(v) for v in how["order"]]
            place = {v: i for i, v in enumerate(order)}
            return {**got, "type": "ordinal", "place": place, "fill": float(round(t.map(place).median()))}
        if kind == "by_version":
            kind = "onehot_rare" if self.version == "linear" else "frequency"
        filled = t.where(t.notna(), got["fill"])
        shares = filled.value_counts(normalize=True)
        shares = shares.loc[sorted(shares.index, key=lambda v: (-shares[v], v))]
        if kind == "frequency" and shares.round(12).nunique() < 2:
            kind = "onehot_rare"  # Equal shares would turn the column into a constant.
        if kind == "frequency":
            return {**got, "type": "frequency", "shares": {k: float(v) for k, v in shares.items()}}
        keep = list(shares.index)
        if kind == "onehot_rare":
            enough = max(10, 0.01 * len(filled)) / len(filled)
            keep = [v for v in shares.index if shares[v] >= enough][:50] or list(shares.index[:20])
        return {**got, "type": "onehot", "keep": keep, "other": len(keep) < len(shares)}

    def _fit_date(self, s, name, how):
        if how["blanks"] == "flag_only":
            return {"type": "flag"}
        d = to_date(s)
        got = {"type": "date", "flag": how["blanks"].endswith("_flag"), "fill": d.quantile(0.5), "start": d.min()}
        if tokens(name) & {"birth", "dob", "birthday", "birthdate"}:
            return {**got, "parts": ["age"]}
        clock = d.dropna()
        got["parts"] = ["year", "month", "weekday", "days"] + (["hour"] if (clock.dt.hour != 0).any() else [])
        return got

    def fit(self, X, y=None):
        self.learned_ = {}
        for name in X.columns:
            how = self.plan[name]
            if how["group"] == "number":
                self.learned_[name] = self._fit_number(X, name, how)
            elif how["group"] == "date":
                self.learned_[name] = self._fit_date(X[name], name, how)
            else:
                self.learned_[name] = self._fit_category(X[name], how)
        self.extras_ = []
        for extra in self.extras:
            x = self._extra(X, extra)
            if x.notna().sum() < 3 or x.nunique() < 2:
                continue
            fill = float(x.median())
            f = number_shape(x)
            action = "keep"
            if abs(f["skew"]) > 1:
                action = "log" if f["skew"] > 0 and not f["negative"] else "yeo_johnson"
            self.extras_.append({**extra, "fill": fill, "shape": self._fit_shape(x.fillna(fill), action)})
        self.source_, self.scale_ = {}, []
        self._make(X, learn=True)
        return self

    # --- applying
    def _extra(self, X, extra):
        a, b = extra["a"], extra["b"]
        if extra["op"] == "days_between":
            return (to_date(X[a]) - to_date(X[b])).dt.total_seconds() / 86400
        # Use the filled values, so a new feature agrees with the columns it comes from.
        x, z = (
            self._fill_number(X, n, self.learned_[n]) if self.learned_[n]["type"] == "number" else to_number(X[n])
            for n in (a, b)
        )
        if extra["op"] == "ratio":
            return (x / z.where(z != 0)).replace([np.inf, -np.inf], np.nan)
        return x - z

    def _make(self, X, learn=False):
        out, taken = {}, set()

        def add(label, values, source, scale=False):
            label = unique_name(label, taken)
            out[label] = np.asarray(values, dtype=np.float64)
            if learn:
                self.source_[label] = source
                if scale:
                    self.scale_.append(label)

        def cycle(label, values, period, source):
            angle = 2 * np.pi * values / period
            add(label + "_sin", np.sin(angle), source)
            add(label + "_cos", np.cos(angle), source)

        for name, got in self.learned_.items():
            s = X[name]
            source = (name,)
            if got["type"] == "flag":
                add(name + "_was_missing", s.isna(), source)
                continue
            if got["type"] == "number":
                add(name, self._shape(self._fill_number(X, name, got), got["shape"]), source, True)
            elif got["type"] == "date":
                d = to_date(s)
                d = d.fillna(got["fill"])
                for part in got["parts"]:
                    if part == "age":
                        now = pd.Timestamp(self.cutoff)
                        now = now.tz_localize("UTC") if now.tzinfo is None else now
                        add(name + "_age_years", (now - d).dt.total_seconds() / 31557600, source, True)
                    elif part == "days":
                        add(name + "_days", (d - got["start"]).dt.total_seconds() / 86400, source, True)
                    elif part == "year":
                        add(name + "_year", d.dt.year, source, True)
                    else:
                        value = {"month": d.dt.month - 1, "weekday": d.dt.dayofweek, "hour": d.dt.hour}[part]
                        if self.version == "linear":
                            cycle(f"{name}_{part}", value, {"month": 12, "weekday": 7, "hour": 24}[part], source)
                        else:
                            add(f"{name}_{part}", value + (part == "month"), source)
            else:
                t = to_text(s)
                if got["type"] == "ordinal":
                    add(name + "_level", t.map(got["place"]).astype("float64").fillna(got["fill"]), source, True)
                else:
                    t = t.where(t.notna(), got["fill"])
                    if got["type"] == "binary":
                        t = t.where(t.isin(got["levels"]), got["fill"])
                        add(f"{name}={got['one']}", t == got["one"], source)
                    elif got["type"] == "frequency":
                        add(name + "_frequency", t.map(got["shares"]).astype("float64").fillna(0.0), source, True)
                    else:
                        for level in got["keep"]:
                            add(f"{name}={level}", t == level, source)
                        if got["other"]:
                            add(f"{name}=(other)", ~t.isin(got["keep"]), source)
            if got["flag"]:
                add(name + "_was_missing", s.isna(), source)
        for extra in self.extras_:
            x = self._extra(X, extra).fillna(extra["fill"])
            add(extra["name"], self._shape(x, extra["shape"]), (extra["a"], extra["b"]), True)
        if len(out) * len(X) > 60_000_000:
            raise ValueError("Too many model columns for memory. Exclude some category columns and try again.")
        return pd.DataFrame(out, index=X.index)

    def transform(self, X):
        return self._make(X)

    def describe(self):
        lines = []
        for name, got in self.learned_.items():
            if got["type"] == "flag":
                lines.append(f"{name}: replaced by a 0/1 column that says whether it was blank")
                continue
            fill = got["fill"]
            fill = f"{fill:.6g}" if isinstance(fill, float) else str(fill)[:40]
            text = "values from similar rows" if got.get("knn") else fill
            text = f"{name}: blanks become {text}" + (", with a was-missing column" if got["flag"] else "")
            if got["type"] == "number":
                shape = got["shape"]
                text += {
                    "keep": "", "log": ", then log", "yeo_johnson": ", then Yeo-Johnson",
                    "cap": f", limited to {shape.get('low', 0):.6g} … {shape.get('high', 0):.6g}",
                }[shape["action"]] + (", with the last extreme values limited" if "limits" in shape else "")
            elif got["type"] == "date":
                text += ", split into " + ", ".join(got["parts"])
            elif got["type"] == "binary":
                text += f", {got['one']} is 1"
            elif got["type"] == "ordinal":
                text = f"{name}: order " + " < ".join(got["place"]) + ", blanks take the middle level"
            elif got["type"] == "frequency":
                text += f", {len(got['shares'])} values become their share of train"
            else:
                text += f", {len(got['keep'])} columns of 0/1" + (" plus one for rare or new values" if got["other"] else "")
            lines.append(text)
        return lines + [f"{e['name']}: new feature" for e in self.extras_]


class ScaleColumns(BaseEstimator, TransformerMixin):
    """Step 7. Bring amounts to a similar size. Columns of 0 and 1 stay as they are."""

    def __init__(self, methods):
        self.methods = methods

    def fit(self, X, y=None):
        self.center_, self.size_ = {}, {}
        for name in X.columns:
            how = self.methods.get(name)
            if not how:
                continue
            x = X[name]
            center, size = float(x.mean()), float(x.std(ddof=0))
            if how == "robust":
                q1, q2, q3 = (float(v) for v in x.quantile([0.25, 0.5, 0.75]))
                if q3 > q1:
                    center, size = q2, q3 - q1
            elif how == "minmax":
                center, size = float(x.min()), float(x.max() - x.min())
            self.center_[name] = center
            self.size_[name] = size if math.isfinite(size) and size > 1e-12 else 1.0
        return self

    def transform(self, X):
        center = np.array([self.center_.get(n, 0.0) for n in X.columns])
        size = np.array([self.size_.get(n, 1.0) for n in X.columns])
        return pd.DataFrame((X.to_numpy(dtype=np.float64) - center) / size, index=X.index, columns=X.columns)

    def describe(self):
        return [f"{n}: minus {self.center_[n]:.6g}, divided by {self.size_[n]:.6g}" for n in self.center_]


class PruneColumns(BaseEstimator, TransformerMixin):
    """Step 8. Remove model columns that are constant or repeat another one in train."""

    def __init__(self, limit=0.999):
        self.limit = limit

    def fit(self, X, y=None):
        usable = [n for n in X.columns if X[n].nunique() > 1]
        if not usable:
            raise ValueError("No usable feature is left. Keep more columns or check the data.")
        self.removed_ = {n: "constant in train" for n in X.columns if n not in set(usable)}
        table = X[usable] if len(X) <= 20000 else X[usable].sample(20000, random_state=settings.SEED)
        if 1 < len(usable) <= 3000:
            with np.errstate(all="ignore"):
                r = np.abs(np.corrcoef(table.to_numpy(), rowvar=False))
            for j in range(1, len(usable)):
                for i in np.flatnonzero(r[j, :j] >= self.limit):
                    if usable[i] not in self.removed_:
                        self.removed_[usable[j]] = "repeats " + usable[i]
                        break
        self.keep_ = [n for n in usable if n not in self.removed_]
        return self

    def transform(self, X):
        return X[self.keep_]

    def describe(self):
        return [f"{n}: removed, {why}" for n, why in self.removed_.items()]


class ReduceColumns(BaseEstimator, TransformerMixin):
    """Step 9. Principal components, used only when the decision says so."""

    def __init__(self, active=False, share=0.95):
        self.active = active
        self.share = share

    @staticmethod
    def spectrum(X):
        table = X.to_numpy(dtype=np.float64)
        middle = table.mean(axis=0)
        with np.errstate(all="ignore"):  # Some processors report false warnings here.
            values, vectors = np.linalg.eigh(np.cov(table - middle, rowvar=False))
        return middle, np.clip(values[::-1], 0, None), vectors[:, ::-1]

    def fit(self, X, y=None):
        self.parts_ = None
        self.before_ = X.shape[1]
        if self.active and X.shape[1] > 1:
            self.middle_, values, vectors = self.spectrum(X)
            n = int(np.searchsorted(np.cumsum(values) / values.sum(), self.share) + 1)
            vectors = vectors[:, : min(n, X.shape[1], max(1, len(X) - 1))]
            # Fix the sign, so the same data always gives the same output.
            vectors = vectors * np.sign(vectors[np.abs(vectors).argmax(axis=0), np.arange(vectors.shape[1])])
            self.parts_ = vectors
        return self

    def transform(self, X):
        if self.parts_ is None:
            return X
        with np.errstate(all="ignore"):
            made = (X.to_numpy(dtype=np.float64) - self.middle_) @ self.parts_
        return pd.DataFrame(made, index=X.index, columns=[f"component_{i + 1}" for i in range(made.shape[1])])

    def describe(self):
        return [] if self.parts_ is None else [f"{self.before_} columns became {self.parts_.shape[1]} components"]


def date_pairs(facts):
    """Every pair of up to three date columns. Whether a pair is meaningful is decided later."""
    dated = [n for n, f in facts.items() if f["group"] == "date" and f["missing"] <= 0.60]
    if not 2 <= len(dated) <= 3:
        return []
    return [
        {"name": f"days_from_{a}_to_{b}", "op": "days_between", "a": b, "b": a}
        for i, a in enumerate(dated) for b in dated[i + 1 :]
    ]


def suggest_features(goal, facts, generate, notes):
    """The AI may propose ratios and differences. The user approves them."""
    numbers = [n for n, f in facts.items() if f["group"] == "number" and f["missing"] <= 0.60 and not few_values(f)]
    if not generate or len(numbers) < 2:
        return []
    live.show("ai", "AI is looking for useful new columns", f"It can divide or subtract two of these: {live.listed(numbers)}.")
    try:
        out = ai_object(
            generate,
            "Suggest at most three new features that would clearly help with this goal, each a ratio or a "
            "difference of two listed columns, such as price divided by area. Suggest none if nothing is obvious. "
            'Return {"features":[{"op":"ratio|difference","a":"exact name","b":"exact name","reason":"short"}]}.',
            {"brief": goal.brief, "task": goal.task, "target": goal.target, "columns": numbers[:60]},
        )
        found = []
        for item in out.get("features", [])[:3]:
            a, b, op = item.get("a"), item.get("b"), item.get("op")
            if a in numbers and b in numbers and a != b and op in ("ratio", "difference") and short(item.get("reason")):
                name = f"{a}_per_{b}" if op == "ratio" else f"{a}_minus_{b}"
                if name not in [f["name"] for f in found]:
                    found.append({"name": name, "op": op, "a": a, "b": b, "reason": short(item["reason"])})
                    live.show("ai", f"AI suggests a new column: {name}", found[-1]["reason"])
        if not found:
            live.show("ai", "AI suggests no new columns", "Nothing would clearly help with this goal.")
        return found
    except Exception as exc:
        notes.append(f"AI feature ideas unavailable ({type(exc).__name__}).")
        live.show("default", "AI could not suggest new columns", "The work goes on without them.")
        return []


def check_ready(train, test, X_train, X_test, y_train, y_test, builder, left_out, target):
    """Step 45 and 48. Every line must be true before anything is exported."""
    sources = {s for parts in builder.source_.values() for s in parts}
    a, b = train.to_numpy(), test.to_numpy()
    checks = {
        "no blank or infinite values in train": bool(np.isfinite(a).all()),
        "no blank or infinite values in test": bool(np.isfinite(b).all()),
        "only numbers are left": all(t.kind in "fiu" for t in [*train.dtypes, *test.dtypes]),
        "same columns in the same order": list(train.columns) == list(test.columns) and train.columns.is_unique,
        "no row was lost or moved": train.index.equals(X_train.index) and test.index.equals(X_test.index),
        "target still matches its rows": y_train is None or (train.index.equals(y_train.index) and test.index.equals(y_test.index)),
        "target and left out columns are not used": not sources & ({target} | set(left_out)),
        "at least one feature is left": train.shape[1] > 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("Final validation failed: " + ", ".join(failed))
    return checks


def inspect_test(X_train, X_test, facts):
    """Step 46. A report only. Nothing here changes a decision."""
    found = []
    for n, f in facts.items():
        if f["unique"] == 0 or f["missing"] > 0.60:
            continue
        a, b = X_train[n], X_test[n]
        blank = int(b.isna().sum())
        if blank and not a.isna().any():
            found.append(f"{n}: {blank} blanks in test but none in train. They get the train value.")
        if f["group"] in ("category", "binary", "ordinal"):
            new = int((~to_text(b).dropna().isin(set(to_text(a).dropna()))).sum())
            if new:
                found.append(f"{n}: {new} test rows have a value that train never had. They are handled as unknown or other.")
        elif f["group"] == "number":
            x, z = to_number(a), to_number(b)
            outside = int(((z < x.min()) | (z > x.max())).sum())
            if outside > 0.05 * max(1, len(z)):
                found.append(f"{n}: {outside} test rows lie outside the range seen in train.")
    return found


def encode_target(y, goal, plan):
    if y is None or goal["task"] != "classification":
        return None
    labels = sorted(y.astype(str).unique())
    positive = plan.get("positive_label")
    if len(labels) == 2 and positive in labels:
        labels = [v for v in labels if v != positive] + [positive]
    return {v: i for i, v in enumerate(labels)}


def read_overrides(value):
    """A dictionary, or the path of an earlier decisions.json."""
    if isinstance(value, (str, Path)):
        try:
            value = json.loads(Path(value).read_text(encoding="utf-8")).get("overrides")
        except (OSError, ValueError, AttributeError):
            raise ValueError(f"{value} could not be read. Upload the decisions.json of an earlier run and give its path.") from None
    if not isinstance(value or {}, dict) or not all(isinstance(v, dict) for v in (value or {}).values()):
        raise ValueError('Overrides must look like {"age": {"blanks": "mean"}}.')
    return value or {}


def prepare_features(result, overrides=None, ask_user=True, previous=None, offer_ideas=False):
    """Box 2. Decide and learn from train only, then apply the same steps to test.

    previous holds the earlier result on a re-run. Only the overridden decisions change then.
    offer_ideas keeps new features suggested by the AI in ready["ideas"], unused, so the website can ask later.
    """
    if result is None:
        print("Finish step 1 first.")
        return None
    goal = Goal(**result.manifest["goal"])
    plan = result.manifest["plan"]
    X, y = result.X_train, result.y_train
    kinds = {n: plan["kinds"][n] for n in X}
    overrides = read_overrides(overrides)
    earlier = {d["column"]: d for d in previous["decisions"] if d["step"] == "columns"} if previous else {}
    # A made column such as sold_on_year contains the name of its source column.
    unknown = {n for n in set(overrides) - set(X) - {"*"} if not previous and not any(c in n for c in X)}
    if unknown:
        raise ValueError("Overrides name unknown columns: " + ", ".join(sorted(unknown)))
    book = Decisions(goal, result.advisor, overrides, previous)
    warn = []
    if len(X) < SMALL_TRAIN:
        warn.append(f"Only {len(X)} train rows. Statistics are shaky with so little data, so check the result with care.")
    if X.shape[1] > len(X):
        warn.append("There are more columns than train rows. Models can easily learn noise here.")
    left_out, fixed = {}, set()

    def leave(name, reason, evidence, by="rule"):
        left_out[name] = reason
        book.log("columns", name, ("keep", "leave_out"), "leave_out", reason, evidence, by)

    def keep_anyway(title, reasons, prompt):
        """One short list. Enter accepts it."""
        print("\n" + title)
        for n, why in reasons.items():
            print(f"  {n} • {why}")
        return set(select_many(X, prompt, reasons)) if ask_user else set()

    # 1 · Inspect train
    print("BOX 2   /   Train-only processing")
    print(f"Learning from {len(X):,} train rows. The {len(result.X_test):,} test rows stay locked.")
    facts = {n: column_facts(X[n], kinds[n]) for n in X}
    for n, f in facts.items():
        user = book.override("columns", n, f)
        if user == "leave_out":
            left_out[n] = "Chosen by the user."
        elif f["group"] == "other":
            fixed.add(n)
            leave(n, f"{kinds[n]} columns are not usable as a model feature", f)
        elif f["unique"] == 0:
            fixed.add(n)
            leave(n, "completely blank in train", f)
        elif f["unique"] == 1 and f["missing"] == 0:
            fixed.add(n)
            leave(n, "the same value in every train row", f)
        elif f["group"] == "category" and f["unique"] > 50 and f["unique"] > 0.9 * X[n].notna().sum():
            fixed.add(n)
            leave(n, "almost every row has its own value, like an ID", f)
        elif user is None and n in earlier:
            if earlier[n]["chosen"] == "leave_out":  # Its whole history stays in the log.
                book.records += [dict(d) for d in previous["decisions"] if d["column"] == n]
            else:
                book.records.append(dict(earlier[n]))
            if earlier[n]["chosen"] == "leave_out":
                left_out[n] = previous["left_out"].get(n, earlier[n]["reason"])
    facts = {n: f for n, f in facts.items() if n not in left_out}

    leaks = leak_check(X[list(facts)], y, goal, kinds)
    for n in [n for n in leaks if previous or "columns" in overrides.get(n, {})]:
        warn.append(f"{n} was kept although it may reveal the answer: {leaks.pop(n)}.")
    if leaks:
        kept = keep_anyway(
            "Possible leakage. These columns almost give the answer away.\nKeep one only if you would already know its value before the answer is known", leaks,
            "Leaky columns to keep anyway • Enter leaves all of them out",
        )
        for n, why in leaks.items():
            if n in kept:
                book.log("columns", n, ("keep", "leave_out"), "keep", "Kept by the user despite: " + why, facts[n], "user")
                warn.append(f"{n} was kept although it may reveal the answer: {why}.")
            else:
                leave(n, "possible leakage, " + why, facts[n], "user" if ask_user else "rule")
        facts = {n: f for n, f in facts.items() if n not in left_out}

    # 2 · Whole numbers can be amounts or labels
    numbers = {n: f for n, f in facts.items() if f["group"] == "number"}
    for n, choice in book.decide("number type", numbers).items():
        if choice == "category":
            facts[n] = column_facts(X[n], "nominal")

    # 3 · Columns that add nothing
    scores, silent, twins = {}, [], []
    if not previous:  # On a re-run the earlier choice of columns stays.
        codes = as_codes(X, facts)
        scores, silent = relation_scores(codes, y, facts, goal.task)
        twins = twin_columns(X, codes, facts, scores)
    weak = {}
    for n, f in ({} if previous else facts).items():
        if f["top_share"] >= 0.99 and not f["small"]:
            weak[n] = (f"{f['top_share']:.1%} of the train rows have the same value", True)
    for a, b, r in twins:
        if a not in weak and b not in weak:
            weak[a] = (f"nearly the same as {b} (correlation {r:.2f})", r < 0.999)
    room = len(facts) - len(weak) - 3
    for n in sorted(silent, key=lambda n: scores.get(n, 0)):
        if n not in weak and room > 0:
            weak[n] = ("no visible link to the target on its own", True)
            room -= 1
    weak = {n: v for n, v in weak.items() if "columns" not in overrides.get(n, {})}
    # The AI may protect a weak column that matters in practice. Exact repeats need no opinion.
    near = {
        n: {"facts": {**facts[n], "concern": why}, "allowed": ("keep", "leave_out"), "default": "leave_out", "why": why}
        for n, (why, close) in weak.items() if close
    }
    answers = book.ask_ai("columns", near) if book.generate and near else {}
    rescued = {n: a for n, a in answers.items() if a["action"] == "keep"}
    for n, a in rescued.items():
        why = "Protected by the AI: " + short(a["reason"])
        book.log("columns", n, ("keep", "leave_out"), "keep", why, facts[n], "AI", float(a["confidence"]))
    for n, a in answers.items():
        if n not in rescued:
            live.show("ai", f"{n}: AI agrees to leave it out", short(a["reason"]), float(a["confidence"]))
    weak = {n: why for n, (why, _) in weak.items() if n not in rescued}
    if len(weak) >= len(facts):
        weak = {}
    if weak:
        kept = keep_anyway(
            "These columns add little and would be left out", weak,
            "Columns to keep anyway • Enter accepts the list",
        )
        for n, why in weak.items():
            if n in kept:
                book.log("columns", n, ("keep", "leave_out"), "keep", "Kept by the user despite: " + why, facts[n], "user")
            else:
                leave(n, why, facts[n], "user" if ask_user else "rule")
        facts = {n: f for n, f in facts.items() if n not in left_out}
    if not facts:
        text = [n for n in left_out if kinds[n] == "text"]
        raise ValueError(
            "No usable feature is left. "
            + (f"Long text such as {text[0]} is not turned into features in this version." if text else "Keep more columns in step 1 or in the lists above.")
        )

    # 4 · Rules first, AI for the unclear cases
    amounts = [n for n, f in facts.items() if f["group"] == "number"]
    if len(X) <= 5000 and 1 < len(amounts) <= 200:
        r = X[amounts].apply(to_number).corr(min_periods=20).abs()
        for n in amounts:
            close = r[n].drop(n)
            facts[n]["related"] = int((close >= 0.5).sum())
    # A column with one value and blanks says only whether it was filled in.
    settled = {}
    for n, f in facts.items():
        if f["unique"] == 1:
            settled[n] = "flag_only"
            book.log("blanks", n, ("flag_only",), "flag_only", "Only one value exists, so blank or not blank is the information.", f, "rule")
    settled.update(book.decide("blanks", {n: f for n, f in facts.items() if n not in settled}))
    live = {n: f for n, f in facts.items() if settled[n] != "flag_only"}
    shaped = book.decide("outliers", {n: f for n, f in live.items() if f["group"] == "number"})
    coded = book.decide("encoding", {n: f for n, f in live.items() if f["group"] in ("category", "binary", "ordinal")})
    steps = {}
    for n, f in facts.items():
        steps[n] = {"group": f["group"], "blanks": settled[n], "outliers": shaped.get(n, "keep"), "encoding": coded.get(n)}
        if f["group"] == "ordinal":
            steps[n]["order"] = list(plan["orders"][n])
        if settled[n] == "knn":
            close = r[n].drop(n)
            steps[n]["related"] = list(close[close >= 0.5].sort_values(ascending=False).index[:5])

    # 5 · New features
    extras = [e for e in date_pairs(facts) if all(settled[e[k]] != "flag_only" for k in "ab")]
    birth = {"birth", "dob", "birthday", "birthdate"}
    pairs = {
        e["name"]: {
            "facts": {"from": e["b"], "to": e["a"]}, "allowed": ("add", "skip"),
            "default": "skip" if (tokens(e["a"]) | tokens(e["b"])) & birth else "add", "why": "Only the meaning of the dates can tell.",
        }
        for e in extras
    }
    wanted = book.settle("new feature", pairs)
    extras = [e for e in extras if wanted[e["name"]] == "add"]
    ideas = suggest_features(goal, live, result.advisor, book.notes) if (ask_user or offer_ideas) and not previous else []
    kept_ideas = []
    for e, answer in previous["ideas"] if previous else ():
        if all(live.get(e[k], {}).get("group") == "number" for k in "ab"):
            user = book.given("new feature", e["name"], {"suggested_by": "AI"}, ("add", "skip"))
            answer = user or answer
            kept_ideas.append((e, answer))
            if answer == "add":
                extras.append({k: e[k] for k in ("name", "op", "a", "b")})
    if ideas and not ask_user:
        kept_ideas = [(e, "skip") for e in ideas]
    elif ideas:
        print("\nNew features suggested by the AI")
        for i, e in enumerate(ideas, 1):
            print(f"  {i}. {e['name']} • {e['reason']}")
        answer = ask("Add these features?", "no", ("yes", "no"))
        kept_ideas = [(e, "add" if answer == "yes" else "skip") for e in ideas]
        for e in ideas:
            book.log("new feature", e["name"], ("add", "skip"), "add" if answer == "yes" else "skip", e["reason"], {"suggested_by": "AI"}, "user")
        if answer == "yes":
            extras += [{k: e[k] for k in ("name", "op", "a", "b")} for e in ideas]

    # 6 · Fit on train only, once for each version
    ready = {"versions": {}, "facts": facts, "left_out": left_out, "warnings": warn, "ideas": kept_ideas, "fixed": fixed}
    keep = list(facts)
    for version in ("linear", "tree"):
        builder = BuildFeatures(steps, tuple(extras), version, plan["date_cutoff"])
        made = [("drop", DropColumns(keep)), ("features", builder)]
        if version == "linear":
            draft = builder.fit_transform(DropColumns(keep).fit_transform(X))
            sizes = {
                n: {"kind": "continuous", "group": "number", "rows": len(X), "missing": 0.0, "unique": int(draft[n].nunique()), "small": len(X) < SMALL_TRAIN, **number_shape(draft[n])}
                for n in builder.scale_
            }
            for n in sizes:  # An override names the source column.
                source = builder.source_[n][0]
                if "scaling" in overrides.get(source, {}) and "scaling" not in overrides.get(n, {}):
                    book.overrides = {**book.overrides, n: {**book.overrides.get(n, {}), "scaling": overrides[source]["scaling"]}}
            methods = book.decide("scaling", sizes, {n: builder.source_[n][0] for n in sizes})
            made.append(("scale", ScaleColumns(methods)))
            made.append(("prune", PruneColumns()))
            scaled = PruneColumns().fit_transform(ScaleColumns(methods).fit_transform(draft))
            made.append(("reduce", ReduceColumns(reduce_choice(book, scaled))))
        else:
            made.append(("prune", PruneColumns()))
        pipe = Pipeline(made)
        train = pipe.fit_transform(X, y)
        test = pipe.transform(result.X_test)
        checks = check_ready(train, test, X, result.X_test, y, result.y_test, pipe.named_steps["features"], left_out, goal.target)
        ready["versions"][version] = {"pipeline": pipe, "train": train, "test": test, "checks": checks}

    used = {d["column"] for d in book.records if d["decided_by"] == "user"}
    for n in overrides:
        if overrides[n] and n not in used and "scaling" not in overrides[n]:
            warn.append(f"The change for {n} had no effect, because that column is not made or not used now.")

    # 7 · Reports
    ready["test_report"] = inspect_test(X, result.X_test, facts)
    ready["target_codes"] = encode_target(y, result.manifest["goal"], plan)
    ready["advice"] = []
    if goal.task == "classification":
        counts = y.astype(str).value_counts()
        weights = {k: round(len(y) / (len(counts) * v), 3) for k, v in counts.items()}
        ready["class_weights"] = weights
        if counts.max() / counts.min() >= 1.5:
            ready["advice"].append(f"The classes are uneven ({counts.max() / counts.min():.1f} to 1). Use class weights when training: {weights}. The data was not changed.")
        if counts.min() < 10:
            ready["advice"].append(f"Class {counts.idxmin()} has only {counts.min()} train rows. Scores for it will be unreliable.")
    elif goal.task == "regression":
        skew = number_shape(pd.to_numeric(y))["skew"]
        if abs(skew) > 1:
            ready["advice"].append(f"The target is skewed ({skew:.1f}). A model may do better on its logarithm. The target was not changed.")
    ready["decisions"] = book.records
    ready["notes"] = book.notes
    ready["overrides"] = overrides
    result.ready = ready
    result.models = {}  # Earlier models used other files.
    if not previous:
        result.review = {}
    result.manifest["history"] = [h for h in result.manifest["history"] if h["action"] != "box 2 finished"]
    record(
        result.manifest["history"], "box 2 finished", left_out=left_out, overrides=overrides,
        decided_by={k: sum(d["decided_by"] == k for d in book.records) for k in ("rule", "AI", "rule default", "user")},
    )
    show_ready(ready)
    return ready


def reduce_choice(book, scaled):
    """Step 44. Decided without asking the user."""
    f = {"group": "table", "features": scaled.shape[1], "rows": len(scaled)}
    user = book.given("reduce", "*", f)
    if user:
        return user == "pca"
    if scaled.shape[1] <= 100 or scaled.shape[1] > 3000 or len(scaled) < SMALL_TRAIN:
        book.log("reduce", "*", ("skip", "pca"), "skip", "Not enough model columns to need it, or too few rows.", f, "rule")
        return False
    values = ReduceColumns.spectrum(scaled)[1]
    needed = int(np.searchsorted(np.cumsum(values) / values.sum(), 0.95) + 1)
    f["columns_for_95_percent"] = needed
    f["share_needed"] = round(needed / scaled.shape[1], 2)
    item = {
        "facts": f, "allowed": ("skip", "pca"), "default": "pca" if f["share_needed"] <= 0.5 else "skip",
        "why": f"{scaled.shape[1]} columns, of which {needed} combined ones carry 95% of the variation.",
    }
    return book.settle("reduce", {"*": item})["*"] == "pca"


def show_ready(ready):
    by = {}
    for d in ready["decisions"]:
        by[d["decided_by"]] = by.get(d["decided_by"], 0) + 1
    print("\nDecisions • " + " • ".join(f"{k} {v}" for k, v in by.items()))
    rows = {}
    for d in ready["decisions"]:
        if d["step"] in ("blanks", "outliers", "encoding"):
            rows.setdefault(d["column"], {})[d["step"]] = d["chosen"] + (" (AI)" if d["decided_by"] == "AI" else "")
    if rows:
        print(pd.DataFrame.from_dict(rows, orient="index").reindex(columns=["blanks", "outliers", "encoding"]).fillna("–").to_string())
        print("Outliers are treated in the linear version only.")
    for title, lines in (
        ("Left out of the model files", [f"{n} • {why}" for n, why in ready["left_out"].items()]),
        ("Test report, for information only", ready["test_report"]),
        ("Advice", ready["advice"]),
        ("Warnings", ready["warnings"] + ready["notes"]),
    ):
        if lines:
            print("\n" + title)
            for line in lines:
                print("  " + line)
    print()
    for name, v in ready["versions"].items():
        print(f"{name}-ready • train {v['train'].shape[0]:,} × {v['train'].shape[1]} • test {v['test'].shape[0]:,} × {v['test'].shape[1]} • {len(v['checks'])} checks passed")
    print("Next • run step 3 to compare models")
