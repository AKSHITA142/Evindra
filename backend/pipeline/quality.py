"""Column types and data quality checks."""

import math
import re

import numpy as np
import pandas as pd

from . import settings
from .helpers import utc_now

KINDS = (
    "discrete",
    "continuous",
    "binary",
    "nominal",
    "ordinal",
    "date",
    "id",
    "text",
    "metadata",
    "empty",
)
NUMERIC = ("discrete", "continuous")
MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
# 2024-03-05, 05/03/2024, 5 Mar 2024, 05-Mar-24 and March 5, 2024
DATE_TEXT = (
    r"(?i)^(?:(?:\d{1,4}[-/.]){2}\d{1,4}\b|\d{4}-\d\d-\d\dT"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?[-\s/.]+{MONTH}[-\s/.,]+(?:\d{{4}}|\d{{2}})\b"
    rf"|{MONTH}[-\s/.]+\d{{1,2}}(?:st|nd|rd|th)?[-\s/.,]+\d{{4}}\b)"
)
# Well-known ordered scales, lowest first. Words in one group share a position.
SCALES = [
    [group.split("|") for group in line.split(" < ")]
    for line in (
        "very low < low < medium|moderate|normal|average < high < very high < critical",
        "xxs < xs < s < m < l < xl < xxl < xxxl",
        "extra small < small < medium < large < extra large",
        "very poor < poor < fair|average < good < very good < excellent",
        "very bad < bad < average|neutral|ok < good < very good|great < excellent",
        "strongly disagree < disagree < neutral < agree < strongly agree",
        "very dissatisfied < dissatisfied < neutral < satisfied < very satisfied",
        "never < rarely < sometimes < often < always",
        "beginner < intermediate < advanced < expert",
        "junior < mid|middle|mid level < senior < lead",
        "bronze < silver < gold < platinum < diamond",
        "high school < diploma < bachelor|bachelors|bachelor s < master|masters|master s < phd|doctorate",
    )
]


def tokens(name):
    return set(re.findall(r"[^\W_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).casefold()))


# Size of each unit within its family. Mixed units convert to the most common one in the column.
UNITS = {
    "mass": {"mg": 1e-6, "g": 1e-3, "gm": 1e-3, "kg": 1.0, "kgs": 1.0, "lb": 0.45359237, "lbs": 0.45359237},
    "length": {
        "mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3, "kms": 1e3,
        "inch": 0.0254, "ft": 0.3048, "mi": 1609.344, "miles": 1609.344,
    },
    "volume": {"ml": 1e-3, "l": 1.0, "ltr": 1.0, "litre": 1.0, "liter": 1.0},
    "time": {
        "ms": 1e-3, "s": 1.0, "sec": 1.0, "secs": 1.0, "min": 60.0, "mins": 60.0,
        "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hours": 3600.0, "days": 86400.0,
    },
    "percent": {"%": 1.0},
    "rupee": {"₹": 1.0, "rs": 1.0, "rs.": 1.0, "inr": 1.0},
    "dollar": {"$": 1.0, "usd": 1.0},
    "euro": {"€": 1.0, "eur": 1.0},
    "pound": {"£": 1.0, "gbp": 1.0},
}
UNIT_FAMILY = {unit: family for family, units in UNITS.items() for unit in units}
CURRENCY = r"₹|\$|€|£|(?:rs\.?|inr|usd|eur|gbp)(?=[\s\d+-])"
# Thousands commas follow 1,234,567 or the Indian 12,34,567 style.
NUMBER_TEXT = re.compile(
    rf"(?P<sign>[+-]?)\s*(?P<before>{CURRENCY})?\s*(?P<sign2>[+-]?)"
    r"(?P<number>\d{1,3}(?:,\d{2,3})*,\d{3}(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"\s*(?P<after>%|₹|\$|€|£|[A-Za-z]+\.?)?",
    flags=re.I,
)


def read_numbers(s):
    """Return numbers and a short note about commas, currencies or units that were read."""
    n = pd.to_numeric(s, errors="coerce").astype("float64")
    n = n.where(np.isfinite(n))
    todo = s.notna() & n.isna()
    if not todo.any() or pd.api.types.is_numeric_dtype(s):
        return n, ""
    counts = s[todo].astype("string").value_counts()
    parsed = {}
    unit_rows = {}
    for text, rows in counts.items():
        m = NUMBER_TEXT.fullmatch(text.strip())
        if not m or (m["before"] and m["after"]) or (m["sign"] and m["sign2"]):
            continue
        unit = m["before"] or m["after"] or ""
        # A single capital letter is more often a size or code than a unit.
        if len(unit) == 1 and unit.isupper() and unit != "L":
            continue
        unit = unit.casefold()
        if unit and unit not in UNIT_FAMILY:
            continue
        value = float(m["number"].replace(",", ""))
        parsed[text] = (-value if "-" in (m["sign"], m["sign2"]) else value, unit)
        if unit:
            unit_rows[unit] = unit_rows.get(unit, 0) + int(rows)
    if not parsed:
        return n, ""
    if len({UNIT_FAMILY[u] for u in unit_rows}) > 1:
        return n, "mixed units or currencies, not converted: " + ", ".join(sorted(unit_rows))
    note = "thousands separators or units removed"
    main = max(unit_rows, key=unit_rows.get) if unit_rows else ""
    if main:
        sizes = UNITS[UNIT_FAMILY[main]]
        note = f"read in {main}"
        if len({sizes[u] for u in unit_rows}) > 1:
            note += ", converted from " + ", ".join(sorted(set(unit_rows) - {main}))
    values = {
        text: round(v * (sizes[u] / sizes[main]), 10) if u else v for text, (v, u) in parsed.items()
    }
    n.loc[todo] = s[todo].astype("string").map(values).astype("float64")
    return n, note


def numeric(s):
    return read_numbers(s)[0]


def dates(s):
    # ISO dates keep year-month-day order regardless of the local date preference.
    text = s.astype("string")
    iso = text.str.match(r"^\d{4}-\d\d-\d\d(?:[T ].*)?$", na=False)
    out = pd.to_datetime(text.where(iso), format="ISO8601", errors="coerce", utc=True)
    compact = text.str.fullmatch(r"\d{8}", na=False)
    if compact.any():
        out.loc[compact] = pd.to_datetime(text[compact], format="%Y%m%d", utc=True, errors="coerce")
    others = ~iso & text.notna() & ~text.str.fullmatch(r"\d+(\.\d+)?", na=False)
    if others.any():
        out.loc[others] = pd.to_datetime(
            text[others], format="mixed", errors="coerce", dayfirst=settings.DAY_FIRST, utc=True
        )
    return out


def looks_like_id(name, v, sample):
    """Recognize identifiers from their values as well as their heading."""
    unique = v.nunique() / len(v)
    if len(v) < 20 or unique < 0.95:
        return False
    words = re.findall(r"[^\W_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).casefold())
    named = words and (
        words[-1] in {"no", "number", "num", "ref", "reference", "key", "code"}
        or set(words)
        & {"waybill", "invoice", "tracking", "barcode", "serial", "sku", "passport", "imei"}
    )
    n = numeric(sample)
    if n.notna().mean() >= 0.8:
        if not (n.dropna() % 1 == 0).all():
            return False
        if named:
            return True
        # Unique whole numbers with almost no gaps count the records, unless they count time.
        full = numeric(v).dropna()
        counted = set(words) & {"year", "month", "week", "day", "time", "hour", "rank", "age"}
        return (
            len(v) >= 50
            and unique == 1
            and not counted
            and (full.max() - full.min() + 1) <= 1.5 * len(full)
        )
    one_word = sample.str.fullmatch(r"\S+").mean() >= 0.95
    has_digits = sample.str.contains(r"\d").mean() >= 0.9
    return bool(one_word and (named or (unique >= 0.99 and has_digits)))


def domain_rule(name, kind):
    """Standard limits for headings with an unmistakable meaning."""
    w = tokens(name)
    if kind in NUMERIC:
        if "age" in w:
            people = not w & {
                "day", "days", "month", "months", "hour", "hours", "account", "building",
                "house", "property", "car", "vehicle", "company", "machine",
            }
            return {"min": 0, "max": 120} if people else {"min": 0}
        # Nothing real weighs or measures zero. Changes, scores and model weights can be zero.
        if w & {"weight", "height"} and not w & {
            "change", "difference", "diff", "delta", "growth", "gain", "loss", "lost", "scaled", "log", "zscore", "score",
            "class", "sample", "model", "factor", "index", "rank", "jump", "wave", "water", "flood", "snow",
            "percent", "pct", "ratio", "extra", "excess",
        }:
            return {"above": 0}
        if w & {
            "price", "salary", "quantity", "qty", "distance", "weight", "height",
            "duration", "population", "area",
        } and not w & {"change", "difference", "diff", "delta", "growth", "scaled", "log", "zscore"}:
            return {"min": 0}
    if kind == "date" and w & {
        "birth", "dob", "signup", "joined", "joining", "created", "purchase", "purchased",
        "registered", "registration", "hired",
    }:
        return {"not_future": True}
    return {}


def breaks_rule(s, kind, rule, now=None):
    """Mark observed values outside a rule."""
    bad = pd.Series(False, index=s.index)
    if not rule:
        return bad
    if kind == "date":
        return dates(s) > pd.Timestamp(now or utc_now())
    n = numeric(s)
    if "above" in rule:
        bad |= n <= rule["above"]
    if "min" in rule:
        bad |= n < rule["min"]
    if "max" in rule:
        bad |= n > rule["max"]
    return bad


def looks_padded(v):
    """True for codes such as 00025. A stray 045 among ordinary counts does not make a code."""
    digits = v[v.str.fullmatch(r"\d+")]
    zeros = digits.str.fullmatch(r"0\d+")
    if not zeros.any():
        return False
    return bool(digits.str.len().nunique() == 1 or zeros.mean() >= 0.05)


def same_values(a, b):
    """True when two columns hold the same values, even if one is text and the other numbers."""
    if a.equals(b):
        return True
    if not a.isna().equals(b.isna()):
        return False
    # Most columns differ within the first rows, so avoid parsing the rest.
    if len(a) > 1000 and not same_values(a.iloc[:1000], b.iloc[:1000]):
        return False
    x, y = numeric(a), numeric(b)
    return bool(x.notna().equals(a.notna()) and y.notna().equals(b.notna()) and x.equals(y))


def entity_columns(frame, kinds, target=None, most_unique=1.0):
    """Repeated references to a person, account or object, such as account_ref."""
    found = []
    for name, s in frame.items():
        if name == target or kinds.get(name) in ("continuous", "date", "binary", "empty"):
            continue
        words = re.findall(r"[^\W_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).casefold())
        named = words and words[-1] in {"id", "ref", "reference", "no", "number", "key"}
        if (kinds.get(name) == "id" or named) and 10 <= s.nunique() < most_unique * s.count():
            found.append(name)
    return found


def label_conflicts(base, goal, kinds):
    """Records with the same reference and the same inputs but different classes."""
    if goal.task != "classification" or not entity_columns(base, kinds, goal.target):
        return []
    inputs = [n for n in base if n != goal.target]
    groups = base.groupby(inputs, dropna=False, sort=False, observed=True)[goal.target]
    disputed = groups.transform("nunique") > 1
    return [int(i) for i in base.index[disputed]]


def date_order(s):
    """Count dates such as 06/02/2025 that fit two readings, and find proof of the real order."""
    parts = s.dropna().astype("string").str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}\b").dropna()
    if parts.empty:
        return 0, "", None
    a, b = parts[0].astype(int), parts[1].astype(int)
    unclear = (a <= 12) & (b <= 12) & (a != b)
    day, month = bool((a > 12).any()), bool((b > 12).any())
    proof = "day" if day and not month else "month" if month and not day else ""
    example = s[parts.index[unclear][0]] if unclear.any() else None
    return int(unclear.sum()), proof, example


def type_hint(s):
    v = s.dropna().astype("string")
    if v.empty:
        return "empty"
    w = tokens(s.name)
    if w & {"id", "uuid", "identifier", "guid", "rowid", "unnamed"}:
        return "id"
    # "index" or "row_index" numbers the records. "price_index" is a measurement.
    if "index" in w and all(x in {"index", "row", "record", "level"} or x.isdigit() for x in w):
        return "id"
    if w & {"metadata", "checksum", "hash", "filename", "filepath"}:
        return "metadata"
    sample = v if len(v) <= 5000 else v.sample(5000, random_state=settings.SEED)
    if (
        w & {"date", "datetime", "timestamp"}
        or sample.str.match(DATE_TEXT).mean() > 0.7
    ):
        if dates(sample).notna().mean() >= 0.7:
            return "date"
    if v.nunique() == 2:
        return "binary"
    if looks_like_id(s.name, v, sample):
        return "id"
    if sample.str.fullmatch(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}").mean() > 0.8:
        return "id"
    if w & {"code", "postal", "zip", "phone", "pin"} or looks_padded(v):
        return "nominal"
    n = numeric(sample)
    if n.notna().mean() >= 0.8:
        if sample.str.fullmatch(r"[+-]?\d{16,}").any():
            return "nominal"
        return "discrete" if (n.dropna() % 1 == 0).all() else "continuous"
    if sample.str.len().median() > 60 or sample.str.count(r"\s+").median() >= 6:
        return "text"
    return "nominal"


def pearson_pairs(arrays, limit=60):
    keys = list(arrays)[:limit]
    if len(keys) < 2:
        return []
    # Keep memory and work bounded on wide tables. This report is descriptive.
    table = pd.DataFrame({k: arrays[k] for k in keys})
    if len(table) > 25000:
        table = table.sample(25000, random_state=settings.SEED)
    corr = table.corr(min_periods=3).to_numpy()
    pairs = [
        {"left": keys[i], "right": keys[j], "pearson": round(float(corr[i, j]), 5)}
        for i, j in zip(*np.triu_indices(len(keys), 1))
        if np.isfinite(corr[i, j]) and abs(corr[i, j]) >= 0.90
    ]
    return sorted(pairs, key=lambda x: -abs(x["pearson"]))


def natural_order(s):
    """Return the levels, lowest first, when every value belongs to one well-known scale."""
    values = s.dropna().astype("string").unique().tolist()
    if not 3 <= len(values) <= 12:
        return []
    words = {v: " ".join(re.findall(r"[^\W_]+", v.casefold())) for v in values}
    for scale in SCALES:
        place = {word: i for i, group in enumerate(scale) for word in group}
        if set(words.values()) <= set(place):
            ranks = {v: place[words[v]] for v in values}
            if len(set(ranks.values())) == len(values):
                return sorted(values, key=ranks.get)
    return []


def quality_report(data, goal=None, kinds=None):
    target = goal.target if goal else None
    rows = []
    arrays = {}
    formats = {}
    for name, s in data.items():
        kind = kinds[name] if kinds else type_hint(s)
        valid = s.dropna()
        unique = int(valid.nunique())
        top = float(valid.value_counts(normalize=True).max()) if len(valid) else 0
        flags = []
        invalid = 0
        outliers = None
        skew = None
        spread = {}
        if kind in NUMERIC:
            num, note = read_numbers(s)
            if note:
                formats[name] = note
            if kind == "discrete":
                num = num.where((num % 1) == 0)
            invalid = int((s.notna() & num.isna()).sum())
            if len(arrays) < 60:
                arrays[name] = num
            a, b = num.quantile([0.25, 0.75])
            outliers = int(((num < a - 1.5 * (b - a)) | (num > b + 1.5 * (b - a))).sum())
            if num.count():
                spread = {
                    k: round(float(v), 6)
                    for k, v in (("mean", num.mean()), ("median", num.median()), ("std", num.std()), ("min", num.min()), ("max", num.max()))
                    if math.isfinite(v)
                }
            if num.count() >= 3 and num.nunique() > 1:
                v = float(num.skew())
                if math.isfinite(v):
                    skew = round(v, 3)
        elif kind == "date":
            invalid = int((s.notna() & dates(s).isna()).sum())
            unclear = date_order(s)[0]
            if unclear:
                order = "day" if settings.DAY_FIRST else "month"
                formats[name] = f"{unclear} dates fit two readings, read as {order} first"
        elif kind == "nominal":
            note = read_numbers(s)[1]
            if note.startswith("mixed"):
                formats[name] = note
                flags.append("mixed units")
        impossible = int(breaks_rule(s, kind, domain_rule(name, kind)).sum())
        if impossible:
            flags.append("impossible values")
        if unique <= 1:
            flags.append("constant among observed" if unique else "empty")
        elif top >= 0.99:
            flags.append("near constant")
        if kind in {"nominal", "text", "id"} and unique >= 20 and unique / len(valid) > 0.8:
            flags.append("high cardinality")
        if kind in ("id", "metadata", "date", "text"):
            flags.append("review " + kind)
        if kind == "id" and unique < len(valid):
            flags.append(f"{len(valid) - unique} repeated IDs")
        if s.isna().mean() > 0.6:
            flags.append("over 60% missing")
        if name == target:
            flags.append("target")
        elif target:
            if same_values(s, data[target]):
                flags.append("exact target copy")
            if tokens(name) & {
                "after",
                "post",
                "outcome",
                "result",
                "prediction",
                "final",
                "label",
            } or (len(target) >= 3 and target.casefold() in name.casefold()):
                flags.append("possible outcome proxy")
        rows.append(
            dict(
                column=name,
                kind=kind,
                missing=int(s.isna().sum()),
                missing_pct=round(float(s.isna().mean() * 100), 2),
                unique=unique,
                invalid_type=invalid,
                impossible=impossible,
                iqr_outliers=outliers,
                skew=skew,
                **spread,
                review=", ".join(flags),
            )
        )
    return {
        "columns": rows,
        "duplicates": int(data.duplicated().sum()),
        "rows": len(data),
        "correlations": pearson_pairs(arrays),
        "correlation_columns": list(arrays),
        "correlation_rows": min(25000, len(data)),
        "number_formats": formats,
        "numeric_columns_total": sum(r["kind"] in NUMERIC for r in rows),
    }


def detect_task(s):
    """Text or at most 20 different values means classes. Many numeric values mean an amount."""
    amounts = numeric(s).notna().sum() >= 0.8 * s.count()
    if s.nunique() <= 20:
        return "classification", f"{s.nunique()} different values"
    return ("regression", "many different numbers") if amounts else ("classification", "text values")


def target_warnings(s, task):
    found = []
    classes = s.nunique()
    if task == "classification":
        share = s.value_counts(normalize=True)
        if classes > 20:
            hint = " The values are numbers, so regression may fit better." if (
                numeric(s).notna().mean() >= 0.8
            ) else ""
            found.append(f"The target has {classes} classes.{hint}")
        elif share.min() < 0.10:
            found.append(
                f"Class {share.idxmin()!r} has only {share.min():.1%} of the rows. "
                "Avoid accuracy as the metric and keep a stratified split."
            )
    elif classes <= 10:
        found.append(f"The target has only {classes} different values. Classification may fit better.")
    return found


def target_health(frame, goal):
    if goal.target is None:
        return {"task": "clustering"}
    s = frame[goal.target]
    if goal.task == "classification":
        counts = s.value_counts()
        return {
            "classes": int(len(counts)),
            "min_count": int(counts.min()),
            "max_count": int(counts.max()),
            "majority_pct": round(float(counts.max() / len(s) * 100), 2),
            "imbalance_ratio": round(float(counts.max() / counts.min()), 3),
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            "warnings": target_warnings(s, goal.task),
        }
    return {
        "warnings": target_warnings(s, goal.task),
        "unique": int(s.nunique()),
        "minimum": float(s.min()),
        "median": float(s.median()),
        "maximum": float(s.max()),
    }


def show_quality(report):
    cols = ["column", "kind", "missing_pct", "unique", "invalid_type", "impossible", "iqr_outliers", "review"]
    screen = pd.DataFrame(report["columns"])[cols].astype(object)
    print(screen.where(screen.notna(), "–").to_string(index=False))
    print(
        "Exact duplicates",
        report["duplicates"],
        "• Numeric pairs with |r| ≥ 0.90",
        len(report["correlations"]),
    )
    for name, note in report["number_formats"].items():
        print("  Format of", name, "•", note)
    for pair in report["correlations"][:10]:
        print("  ", pair)
    if report["numeric_columns_total"] > 60 or report["rows"] > 25000:
        print("Correlations use up to 60 numeric columns and 25,000 sampled rows.")
