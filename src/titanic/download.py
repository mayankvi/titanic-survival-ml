"""Fetch the Titanic dataset from a public mirror into data/raw/.

Kaggle gates its download behind login and competition rules. For a labeled dataset
this small, a stable public mirror with the same schema is simpler and reproducible.
We use the Data Science Dojo mirror, which carries the standard Kaggle columns
(PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin,
Embarked) for all 891 labeled passengers.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "titanic.csv"

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def ensure_raw(force: bool = False) -> Path:
    """Download the dataset if it isn't already on disk. Returns the local path."""
    if RAW_FILE.exists() and not force:
        return RAW_FILE
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, RAW_FILE)
    return RAW_FILE


if __name__ == "__main__":
    path = ensure_raw()
    print(f"data at {path} ({path.stat().st_size} bytes)")
