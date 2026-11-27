"""Data loading and validation for the Titanic dataset.

Kept deliberately small for the scaffold step: load the raw CSVs and validate the
schema so later stages (EDA, modeling) can trust their inputs. No feature
engineering or modeling here yet — that arrives in its own honest step.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# Repo root = two levels up from this file (src/titanic/data.py -> repo/).
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"

# The columns Kaggle's Titanic train.csv is expected to have. We validate against
# this so a malformed download fails loudly instead of silently corrupting results.
EXPECTED_COLUMNS = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
    "Parch", "Ticket", "Fare", "Cabin", "Embarked",
]
TARGET = "Survived"


class DataError(RuntimeError):
    """Raised when the data on disk is missing or does not match the schema."""


def validate(df: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Check a dataframe has the columns we rely on. Returns it unchanged.

    `require_target=False` allows the test set (no 'Survived' column).
    """
    needed = [c for c in EXPECTED_COLUMNS if require_target or c != TARGET]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise DataError(f"missing expected column(s): {missing}")
    return df


def load_raw(kind: str = "train") -> pd.DataFrame:
    """Load data/raw/{kind}.csv and validate its schema.

    kind: 'train' (has the target) or 'test' (no target).
    """
    path = RAW_DIR / f"{kind}.csv"
    if not path.exists():
        raise DataError(
            f"{path} not found — download the data first (see data/README.md).")
    df = pd.read_csv(path)
    return validate(df, require_target=(kind == "train"))
