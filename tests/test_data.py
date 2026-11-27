"""Tests for the data layer. These run without the raw CSVs so CI stays green."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.data import EXPECTED_COLUMNS, TARGET, DataError, validate  # noqa: E402


def _good_frame() -> pd.DataFrame:
    df = pd.DataFrame({c: [0, 1] for c in EXPECTED_COLUMNS})
    df["Pclass"] = [1, 3]
    return df


def test_validate_accepts_full_schema():
    df = _good_frame()
    assert validate(df) is df


def test_validate_allows_missing_target_on_test_set():
    df = _good_frame().drop(columns=[TARGET])
    # require_target=False mirrors Kaggle's test.csv (no 'Survived')
    assert validate(df, require_target=False) is df


def test_validate_rejects_missing_feature():
    df = _good_frame().drop(columns=["Pclass"])
    with pytest.raises(DataError):
        validate(df)


def test_validate_rejects_duplicate_ids():
    df = _good_frame()
    df["PassengerId"] = [7, 7]
    with pytest.raises(DataError, match="PassengerId"):
        validate(df)


def test_validate_rejects_non_binary_target():
    df = _good_frame()
    df[TARGET] = [0, 2]
    with pytest.raises(DataError, match=TARGET):
        validate(df)


def test_validate_rejects_unknown_class():
    df = _good_frame()
    df["Pclass"] = [1, 4]
    with pytest.raises(DataError, match="Pclass"):
        validate(df)
