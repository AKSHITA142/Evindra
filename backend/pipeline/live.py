"""The live log on the website: what is happening right now, in simple words.

The pipeline calls these functions while it works. They do nothing until `start` is called, so the pipeline also
runs without the website. Each line is one JSON object in a file that belongs to the dataset.
"""

import json
from datetime import datetime, timezone

MOST = 6  # Longer lists are cut, so a line stays readable.
STEPS = {
    "blanks": "how to fill the blanks", "outliers": "what to do with extreme values", "encoding": "how to turn words into numbers",
    "scaling": "how to scale the numbers", "number type": "whether these numbers are amounts or codes",
    "columns": "whether to use columns that seem to add little", "new feature": "which date differences to add",
    "reduce": "whether to combine the columns into fewer",
}


class Log:
    def __init__(self, path, told, columns, word, label, plain):
        if path.exists():  # A run that was stopped may have left half a line.
            whole = path.read_bytes().rpartition(b"\n")
            if whole[2]:
                path.write_bytes(whole[0] + whole[1])
        self.file = path.open("a", encoding="utf-8")
        self.columns, self.word, self.label, self.plain = columns, word, label, plain
        self.told = told  # The latest decision for each column, so a later run doesn't repeat it.
        self.same = None  # Decisions with the same outcome are shown as one line.

    def write(self, by, title, text="", sure=None):
        line = {
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "by": by,
            "title": self.plain(title, self.columns), "text": self.plain(text, self.columns),
        }
        if sure is not None:
            line["sure"] = round(sure, 2)
        self.file.write(json.dumps(line, ensure_ascii=False) + "\n")
        self.file.flush()

    def flush(self):
        if self.same:
            (_, choice, reason, by), names = self.same
            self.same = None
            self.write(by, f"{listed(names)}: {choice}", reason)


log = None


def start(*about):
    global log
    log = Log(*about)


def listed(names):
    names = [str(n) for n in names]
    return ", ".join(names[:MOST]) + (f" and {len(names) - MOST:,} more" if len(names) > MOST else "")


def show(by, title, text="", sure=None):
    """`by` is step, ai, rule, default, user or models."""
    if log:
        log.flush()
        log.write(by, title, text, sure)


def flush():
    if log:
        log.flush()


def decided(step, column, choice, reason, by, sure=None):
    if not log or log.told.get((step, column)) == (choice, reason, by):
        return
    log.told[step, column] = (choice, reason, by)
    if by == "user":  # web.py already says what the user did.
        return
    name, choice = log.label(step, column), log.word(step, choice)
    by = {"AI": "ai", "rule default": "default"}.get(by, by)
    if by == "ai":
        show("ai", f"{name}: {choice}", reason, sure)
        return
    key = (step, choice, reason, by)
    if log.same and log.same[0] == key:
        log.same[1].append(name)
    else:
        log.flush()
        log.same = (key, [name])


def percent(share):
    return "under 1%" if 0 < share < 0.01 else "over 99%" if 0.99 < share < 1 else f"{share:.0%}"


def about(column, facts):
    """What the AI is told about a column, shortened."""
    words = []
    if "missing" in facts:
        words = [f"{percent(facts['missing'])} blank", f"{facts['unique']:,} different values"]
    if facts.get("concern"):
        words.append(facts["concern"])
    return f"{column} ({', '.join(words)})" if words else str(column)


def asked(step, waiting):
    """The AI is about to decide this for these columns."""
    if not log:
        return
    names = [about(log.label(step, n), item["facts"]) for n, item in waiting.items()]
    choices = dict.fromkeys(log.word(step, option) for item in waiting.values() for option in item["allowed"])
    show("ai", f"AI is thinking about {STEPS[step]}", f"Looking at {listed(names)}. It can choose from: {'; '.join(choices)}.")
