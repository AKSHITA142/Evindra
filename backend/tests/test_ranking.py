"""Checks of the plain sentences about the winning model."""

from types import SimpleNamespace

import pytest

from pipeline.ranking import read_result


@pytest.mark.parametrize(
    ("metric", "guessing", "seen", "new", "message"),
    [
        ("accuracy", 0.62, 0.95, 0.82, "Some overfitting"),
        ("accuracy", 0.62, 0.99, 0.70, "Overfitting"),
        ("accuracy", 0.62, 0.845, 0.824, "No strong overfitting"),
        ("mae", 1_568_000, 473_000, 521_000, "No strong overfitting"),
        ("mae", 1_568_000, 200_000, 650_000, "Some overfitting"),
    ],
)
def test_overfitting_is_named_by_its_size(
    metric: str, guessing: float, seen: float, new: float, message: str
):
    def folds(value: float) -> dict:
        return {metric: [value * share for share in (0.98, 0.99, 1, 1.01, 1.02)]}

    arena = SimpleNamespace(task="supervised", baseline=folds(guessing))
    winner = {"model": "boosting", "scores": folds(new), "train_scores": folds(seen)}
    _, lines = read_result(arena, [winner], metric, [{metric: new}], {}, [])
    assert [line for line in lines if "verfitting" in line][0].startswith(message)
