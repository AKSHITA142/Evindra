"""Questions in the terminal or in Colab."""

import csv
import math
import re

from .helpers import record


class Cancelled(Exception):
    pass


def ask(label, default="", options=()):
    suffix = " (" + " / ".join(options) + ")" if options else ""
    if default != "":
        suffix += f" [{default}]"
    while True:
        s = input(label + suffix + " > ").strip() or default
        if s == ":q":
            raise Cancelled
        if not options:
            return s
        if s.lower() in options:
            return s.lower()
        print("Use one of the displayed choices.")


def resolve_name(names, entered):
    names = list(names)
    if entered in names:
        return entered
    if re.fullmatch(r"#\d+", entered) and 1 <= int(entered[1:]) <= len(names):
        return names[int(entered[1:]) - 1]
    raise ValueError(f"Unknown column {entered!r}. Enter an exact heading or its #number.")


def select_one(data, prompt, blocked=(), allow_blank=False):
    while True:
        s = ask(prompt)
        if not s and allow_blank:
            return None
        try:
            name = resolve_name(data.columns, s)
            if name in blocked:
                raise ValueError("This column is reserved.")
            return name
        except ValueError as exc:
            print(exc)


def select_many(data, prompt, allowed):
    while True:
        line = ask(prompt)
        if not line:
            return ()
        try:
            values = (
                [line]
                if line in data.columns
                else next(csv.reader([line], skipinitialspace=True, strict=True))
            )
            chosen = tuple(dict.fromkeys(resolve_name(data.columns, v.strip()) for v in values))
            if set(chosen) - set(allowed):
                raise ValueError("Select eligible columns only.")
            return chosen
        except (csv.Error, ValueError) as exc:
            print(exc)


def gate(letter, events, payload, extra=()):
    choice = ask(f"Gate {letter} • confirm", options=("yes", "edit", *extra, "stop"))
    record(events, "gate " + letter, choice=choice, review=payload)
    if choice == "stop":
        raise Cancelled
    return choice


def fraction(text):
    if "/" in text:
        a, b = map(float, text.split("/"))
        if not math.isclose(a + b, 100) or min(a, b) <= 0:
            raise ValueError("Enter train/test percentages adding to 100.")
        f = b / 100
    elif text.endswith("%"):
        f = float(text[:-1]) / 100
    else:
        f = float(text)
        if f > 1:
            f /= 100
    if not 0 < f < 1:
        raise ValueError("Invalid test fraction. Use 80/20 or 20%.")
    return round(f, 10)


def menu_columns(data):
    print("Use the heading or its #number. For several columns separate them with commas.")
    for start in range(0, len(data.columns), 5):
        print(
            "  ".join(
                f"#{i + 1} {data.columns[i]}"
                for i in range(start, min(start + 5, len(data.columns)))
            )
        )
