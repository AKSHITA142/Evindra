"""The exact values behind each decision, such as the value that fills the blanks. All of them were learned from train."""

import json

import pandas as pd

from .improve import WORDS, show

MOST = 8  # Longer lists are cut, so the page stays readable.


def number(value):
    """Short, but never so short that it looks like another value."""
    value = float(value)
    if value == int(value) and abs(value) < 1e15:
        return f"{int(value):,}" if abs(value) >= 10_000 else str(int(value))  # 1987 may be a year.
    return f"{value:,.2f}" if abs(value) >= 10_000 else f"{value:.2f}" if abs(value) >= 100 else f"{value:.4g}"


def listed(parts):
    parts = list(parts)
    return ", ".join(parts[:MOST]) + (f" and {len(parts) - MOST:,} more" if len(parts) > MOST else "")


def blanks(got, count):
    if got["type"] == "flag":
        return "1 when it was blank, 0 when it was not."
    if got.get("knn"):
        return f"Each blank gets its own value, estimated from {listed(got['knn']['near'])}."
    fill = got["fill"]
    if got["type"] == "ordinal":
        # Halfway between two levels belongs to neither, so the place is shown as it is.
        fill = next((name for name, place in got["place"].items() if place == fill), number(fill))
    elif isinstance(fill, pd.Timestamp):
        fill = f"{fill.day} {fill:%b %Y}"
    elif not isinstance(fill, str):
        fill = number(fill)
    if not count:
        return f"There are no blanks now. A blank in new data becomes {fill}."
    return f"{count:,} {'blank becomes' if count == 1 else 'blanks become'} {fill}."


def outliers(shape):
    if shape["action"] == "cap":
        return f"Values below {number(shape['low'])} become {number(shape['low'])}, and values above {number(shape['high'])} become {number(shape['high'])}."
    return ""


def encoding(got):
    if got["type"] == "binary":
        return ", ".join(f"{v} becomes {int(v == got['one'])}" for v in reversed(got["levels"])) + "."
    if got["type"] == "ordinal":
        return listed(f"{name} becomes {place}" for name, place in got["place"].items()) + "."
    if got["type"] == "frequency":
        return listed(f"{name} becomes {share:.3g}" for name, share in got["shares"].items()) + "."
    if got["type"] == "onehot":
        return f"Columns for {listed(got['keep'])}{', and one for all other values' if got['other'] else ''}."
    return ""


def used_values(result):
    """{(step, column): text} for every decision that has an exact value to show."""
    linear, tree = (result.ready["versions"][v]["pipeline"].named_steps for v in ("linear", "tree"))
    learned, out = linear["features"].learned_, {}
    for name, got in learned.items():
        count = int(result.X_train[name].isna().sum() + result.X_test[name].isna().sum())
        out["blanks", name] = blanks(got, count)
        if got["type"] == "number":
            out["outliers", name] = outliers(got["shape"])
        else:
            other = tree["features"].learned_[name]
            text = encoding(got)
            out["encoding", name] = text if other["type"] == got["type"] else f"Linear files: {text} Tree-based files: {encoding(other)}"
    scale = linear["scale"]
    for name, center in scale.center_.items():
        size = scale.size_[name]
        first = {"log": "After the logarithm, each", "yeo_johnson": "After the reshaping, each"}.get(learned.get(name, {}).get("shape", {}).get("action"), "Each")
        out["scaling", name] = f"{first} value minus {number(center)}, then divided by {number(size)}."
    reduce = linear["reduce"]
    if reduce.parts_ is not None:
        out["reduce", "*"] = f"{reduce.before_} columns became {reduce.parts_.shape[1]}."
    if result.models:
        for row in result.models["ranking"].itertuples():
            settings = json.loads(row.settings)
            out["tuning", row.model] = ", ".join(f"{WORDS[k][0]} {show(v)}" for k, v in settings.items())
    return {key: text for key, text in out.items() if text}
