"""The live log, without running the whole pipeline."""

import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline import live
from pipeline.decisions import DECISION_CACHE, Decisions, column_facts
from pipeline.plan import Goal
from pipeline.web import label, plain, word


@pytest.fixture
def lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    DECISION_CACHE.clear()
    path = tmp_path / "log.jsonl"
    path.write_text('{"title": "earlier"}\n{"title": "ha')  # The last run was stopped while it wrote.
    monkeypatch.setattr(live, "log", live.Log(path, {}, ["age", "pay"], word, label, plain))

    def read() -> list[dict]:
        live.flush()
        return [json.loads(line) for line in path.read_text().splitlines()][1:]

    return read


def decide(generate):
    numbers = pd.Series([1.0, None, 3, 50, 4, 5, 6, 7, 8, None] * 30)
    facts = {name: column_facts(numbers, "continuous") for name in ("age", "pay")}
    Decisions(Goal("regression", "price", ""), generate).settle(
        "blanks", {n: {"facts": f, "allowed": ("mean", "median"), "default": "median", "why": "Unclear."} for n, f in facts.items()}
    )


def test_the_ai_shows_what_it_looks_at_and_what_it_chose(lines):
    decide(lambda prompt: json.dumps({"decisions": [{"column": "age", "action": "mean", "confidence": 0.8, "reason": "Ages are even."}]}))
    asked, answer, default = lines()
    assert asked["by"] == "ai" and "age (20% blank" in asked["text"] and "Fill blanks with the average" in asked["text"]
    assert (answer["title"], answer["text"], answer["sure"]) == ("age: Fill blanks with the average", "Ages are even.", 0.8)
    assert (default["by"], default["title"]) == ("default", "pay: Fill blanks with the middle value")


def test_a_failed_answer_shows_no_technical_details(lines):
    def fail(prompt):
        raise RuntimeError("key sk-secret was refused")

    decide(fail)
    shown = lines()
    assert [line["title"] for line in shown][1:] == ["AI could not answer this", "age, pay: Fill blanks with the middle value"]
    assert "secret" not in str(shown) and "Error" not in str(shown)
