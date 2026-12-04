"""Tests for the baseline and CV setup, on synthetic data (no download needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.baseline import (  # noqa: E402
    FEATURES, N_SPLITS, MajorityClass, SexRule, evaluate, make_baseline, splits,
)


def _frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Titanic-shaped random data. Women mostly survive so the signal is learnable."""
    rng = np.random.default_rng(seed)
    sex = rng.choice(["female", "male"], n)
    survived = np.where(sex == "female", rng.random(n) < 0.8, rng.random(n) < 0.2)
    age = rng.uniform(1, 70, n)
    age[rng.random(n) < 0.2] = np.nan
    embarked = rng.choice(["S", "C", "Q"], n).astype(object)
    embarked[:2] = np.nan
    return pd.DataFrame({
        "Survived": survived.astype(int),
        "Pclass": rng.choice([1, 2, 3], n),
        "Sex": sex,
        "Age": age,
        "SibSp": rng.integers(0, 3, n),
        "Parch": rng.integers(0, 3, n),
        "Fare": rng.exponential(30, n),
        "Embarked": embarked,
        # tickets shared by groups of 1-4 people
        "Ticket": [f"T{i // 3}" for i in range(n)],
    })


def test_baseline_handles_missing_values_and_learns_sex_signal():
    df = _frame()
    model = make_baseline().fit(df[FEATURES], df["Survived"])
    proba = model.predict_proba(df[FEATURES])[:, 1]
    assert not np.isnan(proba).any()
    assert proba[df["Sex"] == "female"].mean() > proba[df["Sex"] == "male"].mean()


def test_baseline_ignores_unseen_category():
    df = _frame()
    model = make_baseline().fit(df[FEATURES], df["Survived"])
    new = df[FEATURES].head(1).assign(Embarked="X")  # port not seen in training
    assert model.predict(new).shape == (1,)


def test_sex_rule_and_majority_class():
    df = _frame()
    X, y = df[FEATURES], df["Survived"]
    assert (SexRule().fit(X, y).predict(X) == (df["Sex"] == "female")).all()
    maj = MajorityClass().fit(X, y)
    assert set(maj.predict(X)) == {int(y.mean() > 0.5)}


def test_grouped_splits_never_split_a_ticket():
    df = _frame()
    for tr, va in splits(df["Survived"], df["Ticket"], seed=0):
        assert not set(df["Ticket"].iloc[tr]) & set(df["Ticket"].iloc[va])


def test_splits_are_seeded():
    df = _frame()
    a = splits(df["Survived"], df["Ticket"], seed=3)
    b = splits(df["Survived"], df["Ticket"], seed=3)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b))


def test_evaluate_scores_every_model_on_every_fold():
    scores = evaluate(_frame(), seeds=(0,))
    # 3 models x 2 schemes x N_SPLITS folds
    assert len(scores) == 3 * 2 * N_SPLITS
    assert scores[["accuracy", "roc_auc"]].notna().all().all()
