"""Tests for the data layer. These run without the raw CSVs so CI stays green."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.data import EXPECTED_COLUMNS, TARGET, DataError, validate  # noqa: E402


def _good_frame() -> pd.DataFrame:
    return pd.DataFrame({c: [0, 1] for c in EXPECTED_COLUMNS})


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
