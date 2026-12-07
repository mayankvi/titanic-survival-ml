"""Tests for the engineered features and the iteration setup (synthetic data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic.baseline import FEATURES, N_SPLITS, make_baseline  # noqa: E402
from titanic.features import add_features, family_band, title  # noqa: E402
from titanic.iterate import STEPS, deltas, evaluate, make_model, prepare  # noqa: E402
from test_baseline import _frame  # noqa: E402


def _with_text_columns(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """The baseline test frame plus Name and Cabin, so every feature can be built."""
    df = _frame(n, seed)
    rng = np.random.default_rng(seed)
    titles = np.where(df["Sex"] == "female", rng.choice(["Mrs", "Miss", "Mlle"], n),
                      rng.choice(["Mr", "Master", "Rev"], n))
    df["Name"] = [f"Smith, {t}. John" for t in titles]
    df["Cabin"] = np.where(rng.random(n) < 0.3, "C85", None)
    return df


def test_title_parsing_and_grouping():
    names = pd.Series(["Braund, Mr. Owen Harris", "Moran, Mlle. Anna",
                       "Rothes, the Countess. of (Lucy)", "Palsson, Master. Gosta",
                       "Byles, Rev. Thomas"])
    assert title(names).tolist() == ["Mr", "Miss", "Rare", "Master", "Rare"]


def test_ticket_size_and_fare_per_person():
    df = pd.DataFrame({"Name": ["A, Mr. X"] * 3, "Ticket": ["t1", "t1", "t2"],
                       "Fare": [30.0, 30.0, 8.0], "SibSp": [1, 1, 0],
                       "Parch": [0, 0, 0], "Cabin": ["B5", None, None]})
    out = add_features(df)
    assert out["TicketSize"].tolist() == [2, 2, 1]
    assert out["FarePerPerson"].tolist() == [15.0, 15.0, 8.0]
    assert out["FamilySize"].tolist() == [2, 2, 1]
    assert out["HasCabin"].tolist() == [1, 0, 0]


def test_features_do_not_read_the_target():
    # Shuffling Survived must leave every engineered column unchanged.
    df = _with_text_columns()
    shuffled = df.assign(Survived=df["Survived"].sample(frac=1, random_state=1).to_numpy())
    cols = ["Title", "FamilySize", "TicketSize", "FarePerPerson", "HasCabin"]
    pd.testing.assert_frame_equal(add_features(df)[cols], add_features(shuffled)[cols])


def test_family_band_edges():
    assert family_band(pd.Series([1, 2, 4, 5, 11])).tolist() == [
        "alone", "small", "small", "large", "large"]


def test_step_zero_matches_the_baseline_model():
    # The iteration table is only comparable to baseline.md if step 0 is the same
    # model on the same columns.
    df = prepare(_with_text_columns())
    assert STEPS[0].columns == FEATURES
    a = make_baseline().fit(df[FEATURES], df["Survived"]).predict_proba(df[FEATURES])
    b = make_model(STEPS[0]).fit(df[FEATURES], df["Survived"]).predict_proba(df[FEATURES])
    np.testing.assert_allclose(a, b)


def test_every_step_fits_and_scores_on_the_same_folds():
    df = prepare(_with_text_columns())
    scores = evaluate(df, seeds=(0,))
    assert len(scores) == len(STEPS) * 2 * N_SPLITS
    d = deltas(scores)
    assert d.loc["baseline", "d_accuracy"] == 0
    assert list(d.index) == [s.name for s in STEPS]
