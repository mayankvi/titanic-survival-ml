"""Checks against the real dataset: the numbers quoted in the README and reports.

The other test files use synthetic frames and never touch the network. These
download the CSV on first run (same public mirror as `titanic.download`) and are
marked `data`, so `pytest -m "not data"` skips them when offline.

If one of these fails after a change, either the change moved a reported number
(rerun the report scripts and update the README) or something broke. The
tolerance is 0.002: a single passenger flipping in one validation fold moves the
25-fold mean accuracy by about 0.0002, so this allows a few flips from
floating-point differences between machines but not a real change in the model.
"""
import sys
import urllib.error
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from titanic import baseline, iterate  # noqa: E402
from titanic.data import load  # noqa: E402

pytestmark = pytest.mark.data
TOL = 0.002


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    try:
        return load()
    except (urllib.error.URLError, OSError) as e:
        pytest.skip(f"dataset not available: {e}")


@pytest.fixture(scope="module")
def scores(df) -> pd.DataFrame:
    # Only the two steps the README quotes, to keep this under ~10 seconds.
    steps = [iterate.STEPS[0], iterate.STEPS[3]]
    return iterate.evaluate(iterate.prepare(df), steps=steps)


def _mean(scores, step, scheme="grouped by ticket"):
    s = scores[(scores["step"] == step) & (scores["scheme"] == scheme)]
    assert len(s) == baseline.N_SPLITS * len(baseline.SEEDS)
    return s["accuracy"].mean(), s["roc_auc"].mean()


def test_dataset_is_the_one_the_reports_describe(df):
    # Counts quoted in reports/eda.md. A different mirror or a changed file
    # shows up here before it shows up as an unexplained score change.
    assert len(df) == 891
    assert df["Survived"].sum() == 342
    assert df["Age"].isna().sum() == 177
    assert df["Cabin"].isna().sum() == 687
    assert df["Ticket"].nunique() == 681


def test_baseline_score_matches_report(scores):
    acc, auc = _mean(scores, "baseline")
    assert acc == pytest.approx(0.791, abs=TOL)
    assert auc == pytest.approx(0.851, abs=TOL)


def test_final_model_score_matches_report(scores):
    acc, auc = _mean(scores, "+ cabin flag")
    assert acc == pytest.approx(0.829, abs=TOL)
    assert auc == pytest.approx(0.872, abs=TOL)


def test_evaluation_is_deterministic(df):
    # Seeds and folds are fixed, so two runs must give identical numbers.
    # Anything unseeded (a model's random_state, a shuffle) breaks this.
    prepared = iterate.prepare(df)
    step = [iterate.STEPS[4]]  # boosted trees: the only model with a random_state
    a = iterate.evaluate(prepared, steps=step, seeds=(0,))
    b = iterate.evaluate(prepared, steps=step, seeds=(0,))
    pd.testing.assert_frame_equal(a, b)


def test_baseline_module_and_iterate_step_zero_agree(df):
    # baseline.py and iterate.py each have their own evaluate(); step 0 of the
    # iteration table is meant to be the same model on the same folds.
    b = baseline.evaluate(df, seeds=(0,))
    b = b[(b["model"] == "logistic regression")].reset_index(drop=True)
    i = iterate.evaluate(iterate.prepare(df), steps=[iterate.STEPS[0]], seeds=(0,))
    pd.testing.assert_series_equal(b["accuracy"], i["accuracy"])
    pd.testing.assert_series_equal(b["roc_auc"], i["roc_auc"])
