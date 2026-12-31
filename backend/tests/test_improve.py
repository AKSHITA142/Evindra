"""The ranges to try next come from the trials of the winning model."""

import pytest

from pipeline.improve import advise, next_range


@pytest.mark.parametrize(
    ("kind", "limits", "tried", "best", "expected"),
    [
        ("log", (0.01, 100), {1, 10, 100}, 10, (3.2, 32)),  # Halfway to the values next to it.
        ("log", (0.01, 100), {1, 10}, 10, (3.2, 100)),  # Nothing higher was tried, so go past it.
        ("log", (0.01, 100), {50, 100}, 100, (50, 100)),  # Never outside the allowed values.
        ("whole", (2, 15), {4, 5, 6}, 5, (4, 6)),
        ("whole", (3, 30), {5, 10}, 5, (3, 8)),
        ("number", (0.5, 1), {0.6, 0.8}, 0.6, (0.5, 0.7)),
        ("log", (0.01, 0.3), {0.098, 0.1, 0.13}, 0.1, (0.05, 0.2)),  # Close values don't make it narrow.
        ("whole", (50, 500), {150, 151}, 150, (105, 195)),
    ],
)
def test_the_range_lies_around_the_best_value(kind, limits, tried, best, expected):
    low, high = next_range(kind, limits, tried, best)
    assert (low, high) == pytest.approx(expected)
    assert limits[0] <= low <= best <= high <= limits[1]


def test_a_setting_that_never_changed_is_not_called_tested():
    item = advise("gamma", ("log", 0.0001, 1), [{"C": 1.0}, {"C": 5.0}], {"C": 5.0})
    assert (item["tested"], item["best"], item["next"]) == (False, "standard", "0.0001 to 1")


def test_a_standard_value_that_beat_the_others_stays():
    item = advise("gamma", ("log", 0.0001, 1), [{"C": 1.0}, {"C": 1.0, "gamma": 0.5}], {"C": 1.0})
    assert item["next"] == "keep the standard value"


def test_the_tip_says_when_the_best_value_was_the_highest():
    item = advise("C", ("log", 0.01, 100), [{"C": 1.0}, {"C": 8.0}], {"C": 8.0})
    assert "higher values may be better" in item["tip"]
