"""The confirmed goal and plan, and the result that travels from step to step."""

from dataclasses import dataclass, field

import pandas as pd

from . import settings
from .helpers import utc_now


@dataclass(frozen=True)
class Goal:
    task: str
    target: str | None
    brief: str


@dataclass
class Plan:
    strategy: str
    metric: str
    test_fraction: float = 0.2
    key: str | None = None
    family: str = "unsure"
    cost: str = "equal"
    positive_label: str | None = None
    exclude: tuple = ()
    seed: int = settings.SEED
    kinds: dict = field(default_factory=dict)
    rules: dict = field(default_factory=dict)
    orders: dict = field(default_factory=dict)
    normalize: tuple = ()
    merges: dict = field(default_factory=dict)  # {column: {variant: spelling to keep}}
    drop_repeats: bool = False  # Remove rows that differ only in identifiers.
    date_cutoff: str = field(default_factory=utc_now)


@dataclass
class Result:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series | None
    y_test: pd.Series | None
    manifest: dict
    raw_quality: dict
    train_quality: dict
    split_keys: pd.Series | None = None
    advisor: object = field(default=None, repr=False)  # The AI, if allowed for this file
    ready: dict = field(default_factory=dict, repr=False)  # Filled by box 2
    models: dict = field(default_factory=dict, repr=False)  # Filled by box 3
    review: dict = field(default_factory=dict, repr=False)  # Filled at Gate C
    test_uses: int = 0  # How often models were scored on the test set


METRICS = {
    "classification": (
        "f1_macro",
        "balanced_accuracy",
        "accuracy",
        "recall",
        "precision",
        "f2",
        "f0_5",
        "roc_auc",
        "average_precision",
    ),
    "regression": ("mae", "rmse", "r2"),
    "clustering": ("silhouette", "davies_bouldin"),
}
BINARY_METRICS = {"recall", "precision", "f2", "f0_5", "roc_auc", "average_precision"}
