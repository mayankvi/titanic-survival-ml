"""Baseline model and the cross-validation setup the rest of the project uses.

Run it as a module; it prints a table and writes reports/baseline.md:

    python -m titanic.baseline

The model is logistic regression on the raw columns with minimal preprocessing.
Every fitted step (imputers, scaler, one-hot encoder) sits inside one sklearn
Pipeline, so each CV fold fits them on its training rows only.

Two references are scored on the same folds so the model has something to beat:
predicting "died" for everyone, and the rule "women survive, men don't".

Each model is scored twice:
  * plain StratifiedKFold, and
  * StratifiedGroupKFold grouped by Ticket, so passengers on one ticket never sit
    on both sides of a split.
The EDA found that people on a shared ticket often share an outcome. If the grouped
score comes out lower, the plain one was getting some credit for that.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import TARGET, load
from .download import REPO_ROOT

REPORT_DIR = REPO_ROOT / "reports"

N_SPLITS = 5
# Five repeats with different shuffles. One 5-fold run on 891 rows shifts by around a
# point between seeds, more than the stratified-vs-grouped gap, so I average over five.
SEEDS = (0, 1, 2, 3, 4)

NUMERIC = ["Age", "SibSp", "Parch"]
FARE = ["Fare"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]
FEATURES = NUMERIC + FARE + CATEGORICAL


def make_baseline() -> Pipeline:
    """Logistic regression on raw columns.

    - Age: median imputation plus a missing-indicator column. The EDA showed
      passengers without a recorded age survived less (29% vs 41%).
    - Fare: log1p, since it is heavily right-skewed. Left as the per-ticket price
      for now; per-person fare is an iteration step.
    - Pclass is one-hot encoded rather than treated as a number, so the model
      doesn't assume the 1st->2nd gap equals the 2nd->3rd gap.
    - Embarked: two missing rows, filled with the most common port.
    Name, Ticket and Cabin are left out for now; they need feature work first.
    """
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), NUMERIC),
        ("fare", make_pipeline(SimpleImputer(strategy="median"),
                               FunctionTransformer(np.log1p), StandardScaler()), FARE),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


class SexRule(ClassifierMixin, BaseEstimator):
    """Predicts survival for women and death for men. Nothing is learned."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = (X["Sex"] == "female").to_numpy(dtype=float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (X["Sex"] == "female").to_numpy(dtype=int)


class MajorityClass(ClassifierMixin, BaseEstimator):
    """Predicts the training fold's most common class for every row."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        # A constant score: ROC AUC comes out at exactly 0.5.
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return np.full(len(X), int(self.rate_ > 0.5))


def models() -> dict[str, BaseEstimator]:
    return {
        "majority class": MajorityClass(),
        "sex rule": SexRule(),
        "logistic regression": make_baseline(),
    }


def splits(y: pd.Series, groups: pd.Series | None, seed: int):
    """Fold indices for one repeat. With `groups`, no group spans two folds."""
    if groups is None:
        cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
        return list(cv.split(np.zeros(len(y)), y))
    cv = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


@dataclass
class FoldScore:
    model: str
    scheme: str
    seed: int
    fold: int
    accuracy: float
    roc_auc: float


def evaluate(df: pd.DataFrame, seeds=SEEDS) -> pd.DataFrame:
    """Score every model under both CV schemes. One row per (model, scheme, fold).

    Every model sees exactly the same folds within a (scheme, seed), so differences
    between models aren't down to one getting easier folds.
    """
    X, y = df[FEATURES], df[TARGET]
    schemes = {"stratified": None, "grouped by ticket": df["Ticket"]}
    rows = []
    for scheme, groups in schemes.items():
        for seed in seeds:
            for fold, (tr, va) in enumerate(splits(y, groups, seed)):
                for name, model in models().items():
                    model.fit(X.iloc[tr], y.iloc[tr])
                    proba = model.predict_proba(X.iloc[va])[:, 1]
                    pred = model.predict(X.iloc[va])
                    rows.append(FoldScore(
                        name, scheme, seed, fold,
                        accuracy_score(y.iloc[va], pred),
                        roc_auc_score(y.iloc[va], proba),
                    ))
    return pd.DataFrame([r.__dict__ for r in rows])


def agreement_with_sex_rule(df: pd.DataFrame, seed: int = 0) -> float:
    """Share of passengers where the model's out-of-fold prediction (grouped CV,
    one seed) matches the sex rule. Similar accuracy alone doesn't show this."""
    X, y = df[FEATURES], df[TARGET]
    pred = np.empty(len(df), dtype=int)
    for tr, va in splits(y, df["Ticket"], seed):
        pred[va] = make_baseline().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
    return float((pred == SexRule().predict(X)).mean())


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and std across all folds of all repeats, per model and scheme."""
    out = scores.groupby(["model", "scheme"], sort=False)[["accuracy", "roc_auc"]].agg(
        ["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out


def build_report(df: pd.DataFrame, scores: pd.DataFrame) -> str:
    from .eda import _md  # same small markdown-table helper as the EDA report

    summary = summarize(scores)
    lr = scores[scores["model"] == "logistic regression"]
    # Per-repeat means, so the plain-vs-grouped gap can be compared seed by seed.
    per_seed = lr.groupby(["scheme", "seed"])[["accuracy", "roc_auc"]].mean().unstack(0)
    gap_acc = (per_seed[("accuracy", "stratified")]
               - per_seed[("accuracy", "grouped by ticket")])
    gap_auc = (per_seed[("roc_auc", "stratified")]
               - per_seed[("roc_auc", "grouped by ticket")])
    gap_tbl = pd.DataFrame({"accuracy_gap": gap_acc, "roc_auc_gap": gap_auc})

    s = []
    s.append("# Baseline\n")
    s.append("Generated by `python -m titanic.baseline`. Don't edit by hand; rerun "
             "the script.\n")
    s.append(f"{len(df)} passengers. {N_SPLITS}-fold CV repeated with "
             f"{len(SEEDS)} different shuffles (seeds {', '.join(map(str, SEEDS))}), "
             f"so each number is the mean of {N_SPLITS * len(SEEDS)} folds. "
             "std is across those folds.\n")
    s.append("## Model\n")
    s.append("Logistic regression on `" + "`, `".join(FEATURES) + "`. Age gets "
             "median imputation and a missing flag, Fare is log1p'd, Pclass, Sex "
             "and Embarked are one-hot encoded. All of it is fit inside each fold. "
             "Name, Ticket and Cabin aren't used yet.\n")
    s.append("## Results\n")
    s.append(_md(summary) + "\n")
    s.append("## Plain vs grouped CV\n")
    s.append(f"Logistic regression, mean over the {N_SPLITS} folds of each repeat; gap = "
             "stratified minus grouped:\n")
    s.append(_md(gap_tbl, floatfmt="{:+.3f}") + "\n")

    m = summary.xs("grouped by ticket", level="scheme")
    lr_acc, rule_acc = m.loc["logistic regression", "accuracy_mean"], m.loc["sex rule", "accuracy_mean"]
    lr_auc, rule_auc = m.loc["logistic regression", "roc_auc_mean"], m.loc["sex rule", "roc_auc_mean"]
    agree = agreement_with_sex_rule(df)
    lr_std = m.loc["logistic regression", "accuracy_std"]
    s.append("## What this says\n")
    s.append(f"- On accuracy the model barely beats the sex rule: {lr_acc:.3f} vs "
             f"{rule_acc:.3f} (grouped CV), well inside the fold-to-fold std "
             f"({lr_std:.3f}). The two agree on {agree:.1%} of passengers "
             "(out-of-fold predictions, seed 0).\n")
    s.append(f"- ROC AUC separates them more: {lr_auc:.3f} vs {rule_auc:.3f}. The rule "
             "gives only two scores, so it can't order passengers within a sex. The "
             "model can rank, say, 3rd class men below 1st class men, which helps "
             "the ranking even where the 0.5 cutoff doesn't change.\n")
    s.append(f"- Grouping by ticket costs the model {gap_acc.mean():.3f} accuracy and "
             f"{gap_auc.mean():.3f} AUC on average (up to {gap_acc.max():.3f} "
             "accuracy on one seed). That's small. Fare is shared within a ticket, "
             "so the features do carry some ticket identity, but a linear model on "
             "these columns has little room to memorize groups. The gap should "
             "matter more with ticket-group or surname features, or a more flexible "
             "model. From here on, grouped CV is the number I report.\n")
    return "\n".join(s)


def main() -> Path:
    df = load()
    scores = evaluate(df)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "baseline.md"
    out.write_text(build_report(df, scores), encoding="utf-8")
    print(summarize(scores).round(3).to_string())
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
