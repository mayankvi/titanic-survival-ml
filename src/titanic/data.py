"""Data loading and validation for the Titanic dataset.

Kept small for the scaffold step: fetch the raw CSV (if needed), load it, and
validate the schema so later stages (EDA, modeling) can trust their inputs. No
feature engineering or modeling here yet — that arrives in its own step.
"""
from __future__ import annotations

import pandas as pd

from .download import RAW_FILE, ensure_raw

# The columns the Titanic CSV is expected to have. Validating against this makes a
# bad or partial download fail loudly instead of silently corrupting results.
EXPECTED_COLUMNS = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
    "Parch", "Ticket", "Fare", "Cabin", "Embarked",
]
TARGET = "Survived"


class DataError(RuntimeError):
    """Raised when the data on disk is missing or doesn't match the schema."""


def validate(df: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Check a dataframe has the columns we rely on. Returns it unchanged."""
    needed = [c for c in EXPECTED_COLUMNS if require_target or c != TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise DataError(f"missing expected column(s): {missing}")
    # Value checks on the columns later stages key on. A mirror that changed its
    # encoding (e.g. Survived as "yes"/"no") should fail here, not in a model.
    if not df["PassengerId"].is_unique:
        raise DataError("PassengerId is not unique")
    if TARGET in df.columns and not df[TARGET].isin([0, 1]).all():
        raise DataError(f"{TARGET} has values other than 0/1")
    if not df["Pclass"].isin([1, 2, 3]).all():
        raise DataError("Pclass has values other than 1/2/3")
    return df


def load(download: bool = True) -> pd.DataFrame:
    """Load the Titanic data, downloading it first if it isn't present."""
    if download:
        ensure_raw()
    if not RAW_FILE.exists():
        raise DataError(f"{RAW_FILE} not found — run titanic.download.ensure_raw().")
    return validate(pd.read_csv(RAW_FILE))
