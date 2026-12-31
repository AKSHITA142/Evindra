"""What to try next with the winning model, worked out from its own trials and without AI."""

import math

from .models import GROUPINGS, MODEL_NAMES, MODELS

# Every setting in words, and what it does.
WORDS = {
    "strength": ("Strength", "How strongly the model is kept simple. Higher is simpler."),
    "C": ("C", "How hard the model tries to fit every row. Too high, and it starts memorising."),
    "gamma": ("Gamma", "How closely the model follows small details. Too high, and it starts memorising."),
    "n_neighbors": ("Neighbours", "How many similar rows decide the answer. Higher is smoother."),
    "vote": ("Vote", "Whether closer rows count more (distance) or all count the same (uniform)."),
    "learning_rate": ("Learning rate", "How big each learning step is. Smaller steps need more rounds."),
    "rounds": ("Rounds", "How many small trees are built one after another."),
    "leaves": ("Leaves", "How many end points one tree may have. Higher finds more detail."),
    "min_samples_leaf": ("Rows per leaf", "The fewest rows behind one answer. Higher is simpler."),
    "l2": ("L2", "How strongly the model is kept simple. Higher is simpler."),
    "max_depth": ("Depth", "How many questions a tree may ask in a row. Higher finds more detail."),
    "min_child_weight": ("Child weight", "How much data a branch needs. Higher is simpler."),
    "subsample": ("Share of rows", "The part of the rows that each tree sees."),
    "columns": ("Share of columns", "The part of the columns that each tree sees."),
    "n_estimators": ("Trees", "How many trees vote together. More is steadier but slower."),
    "max_features": ("Share of columns", "The part of the columns that each question may use."),
    "neurons": ("Neurons", "The size of the network. Higher finds more detail."),
    "alpha": ("Alpha", "How strongly the network is kept simple. Higher is simpler."),
    "n_clusters": ("Groups", "How many groups the model makes."),
    "shape": ("Shape", "Whether groups may be tilted (full) or not (diag)."),
    "threshold": ("Threshold", "How close rows must be to join. Higher makes rougher groups."),
    "class_weights": ("Class weights", "Whether rows of a rare class count more (balanced)."),
    "target": ("Target", "Whether the model learns the value itself or its logarithm (log)."),
}
def tidy(value):
    return float(f"{value:.2g}")


def show(value):
    if isinstance(value, str):
        return value
    return f"{value:,}" if isinstance(value, int) else f"{value:.3g}" if abs(value) < 1000 else f"{value:,.0f}"


def next_range(kind, limits, tried, best):
    """Around the best value, as far as the values next to it. Past it when nothing further was tried."""
    low_limit, high_limit = limits
    low = max((v for v in tried if v < best), default=None)
    high = min((v for v in tried if v > best), default=None)
    log = kind == "log"
    middle = (lambda a, b: math.sqrt(a * b)) if log else (lambda a, b: (a + b) / 2)
    beyond = (lambda b, other: b * b / other) if log else (lambda b, other: 2 * b - other)
    start = middle(low, best) if low is not None else beyond(best, high)
    end = middle(best, high) if high is not None else beyond(best, low)
    # A trial changes several settings at once, so a value close by proves little. Keep some room on both sides.
    room = 0.1 * (high_limit - low_limit)
    if kind == "whole":
        room = max(1, round(room))
    near, far = (best / 2, best * 2) if log else (best - room, best + room)
    start, end = max(low_limit, min(start, near)), min(high_limit, max(end, far))
    if kind == "whole":
        return math.floor(start), math.ceil(end)
    # Rounding must not push the best value or the limits out of the range.
    return max(low_limit, min(tidy(start), best)), min(high_limit, max(tidy(end), best))


def advise(name, limits, trials, best):
    """One setting: its best value, and the values that are worth trying next."""
    kind, *limits = limits
    label, about = WORDS[name]
    tried = {p[name] for p in trials if name in p}
    value = best.get(name)
    item = {"name": name, "label": label, "about": about, "best": "standard" if value is None else show(value), "tip": ""}
    if kind == "pick":
        left = [v for v in limits if v not in tried]
        return {**item, "tested": len(tried) > 1, "next": " or ".join(left) if left else f"keep {value}"}
    if value is None and tried:
        return {**item, "tested": True, "next": "keep the standard value"}
    if len(tried) < 2:
        return {**item, "tested": False, "next": f"{show(limits[0])} to {show(limits[1])}"}
    low, high = next_range(kind, limits, tried, value)
    if low == high:
        return {**item, "tested": True, "next": f"keep {show(value)}"}
    if value == max(tried) and high > value:
        item["tip"] = f"The best value of {label} was the highest one tried, so higher values may be better."
    elif value == min(tried) and low < value:
        item["tip"] = f"The best value of {label} was the lowest one tried, so lower values may be better."
    return {**item, "tested": True, "next": f"{show(low)} to {show(high)}"}


def next_steps(name, best, tried, ranges, beats):
    """The section "Want to improve it further?" for the winning model. tried holds the settings of all its trials."""
    items = [advise(n, limits, tried, best) for n, limits in ranges.items()]
    tips = [i.pop("tip") for i in items]
    if not beats:
        tips.insert(0, "This model does not beat a simple guess, so better data will help more than other settings.")
    version = {**MODELS, **GROUPINGS}[name]["version"]
    return {"model": MODEL_NAMES[name], "file": f"train_{version}.csv", "settings": items, "tips": [t for t in tips if t]}
