"""Tests for the EDA helpers, on a tiny hand-built frame (no download needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.eda import missingness, survival_by, ticket_group_size  # noqa: E402


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Survived": [1, 0, 1, 0],
        "Sex": ["female", "male", "female", "male"],
        "Age": [30.0, np.nan, np.nan, 40.0],
        "Ticket": ["A", "A", "B", "C"],
        "Fare": [10.0, 10.0, 5.0, 7.0],
    })


def test_missingness_lists_only_columns_with_gaps():
    out = missingness(_frame())
    assert list(out.index) == ["Age"]
    assert out.loc["Age", "missing"] == 2
    assert out.loc["Age", "share"] == 0.5


def test_survival_by_sex():
    out = survival_by(_frame(), "Sex")
    assert out.loc["female", "survival_rate"] == 1.0
    assert out.loc["male", "survival_rate"] == 0.0
    assert out["n"].sum() == 4


def test_ticket_group_size_counts_shared_tickets():
    assert ticket_group_size(_frame()).tolist() == [2, 2, 1, 1]
