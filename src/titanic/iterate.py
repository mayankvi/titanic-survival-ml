"""Feature and model iterations, each scored against the baseline on the same folds.

    python -m titanic.iterate

Writes reports/iterate.md. Each step adds one idea to the previous step, so the
table reads as a sequence of deltas. Everything is scored on grouped-by-ticket CV
with the same seeds and folds as the baseline; the stratified score is kept only
to watch the leak gap.

The steps:
  0. baseline        - the logistic regression from baseline.py
  1. + title         - Mr/Mrs/Miss/Master/Rare from Name
  2. + family        - family band (alone/small/large) and per-person fare
                       instead of per-ticket fare
  3. + cabin flag    - whether a cabin is recorded
  4. boosted trees   - HistGradientBoosting on the step-3 columns

Hyperparameters for the tree model are fixed up front, not tuned on these folds.
With 891 rows and the differences I'm looking at (about a point of accuracy), a
grid search on the same CV would mostly pick up fold noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .baseline import REPORT_DIR, SEEDS, splits
from .data import TARGET, load
from .features import add_features, family_band


@dataclass
class Step:
    name: str
    numeric: list[str]
    skewed: list[str]          # log1p'd before scaling
    categorical: list[str]
    binary: list[str] = field(default_factory=list)  # passed through as 0/1
    model: str = "logreg"

    @property
    def columns(self) -> list[str]:
        return self.numeric + self.skewed + self.categorical + self.binary


STEPS = [
    Step("baseline", ["Age", "SibSp", "Parch"], ["Fare"], ["Pclass", "Sex", "Embarked"]),
    Step("+ title", ["Age", "SibSp", "Parch"], ["Fare"],
         ["Pclass", "Sex", "Embarked", "Title"]),
    # SibSp/Parch are replaced by the band; Fare by the per-person version.
    Step("+ family", ["Age"], ["FarePerPerson"],
         ["Pclass", "Sex", "Embarked", "Title", "FamilyBand"]),
    Step("+ cabin flag", ["Age"], ["FarePerPerson"],
         ["Pclass", "Sex", "Embarked", "Title", "FamilyBand"], ["HasCabin"]),
    Step("boosted trees", ["Age"], ["FarePerPerson"],
         ["Pclass", "Sex", "Embarked", "Title", "FamilyBand"], ["HasCabin"],
         model="hgb"),
]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Raw table -> table with every column any step uses. Call on the full data."""
    out = add_features(df)
    out["FamilyBand"] = family_band(out["FamilySize"])
    return out


def make_model(step: Step) -> Pipeline:
    if step.model == "logreg":
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), step.numeric),
            ("skew", make_pipeline(SimpleImputer(strategy="median"),
                                   FunctionTransformer(np.log1p), StandardScaler()),
             step.skewed),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")),
             step.categorical),
            ("bin", "passthrough", step.binary),
        ])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])

    # Trees don't need scaling or a log on fare, and HistGradientBoosting handles
    # NaN in Age on its own (it learns which side missing values go). Categoricals
    # are one-hot encoded, same as for the linear model; with 5 low-cardinality
    # columns that's 16 columns.
    pre = ColumnTransformer([
        ("num", "passthrough", step.numeric + step.skewed + step.binary),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore",
                                            sparse_output=False)),
         step.categorical),
    ])
    # Shallow trees, a slow learning rate and a minimum leaf size of 20, chosen up
    # front to keep the model small for ~700 training rows per fold. Not tuned.
    clf = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
        random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(df: pd.DataFrame, steps=STEPS, seeds=SEEDS) -> pd.DataFrame:
    """One row per (step, scheme, seed, fold). Same folds for every step."""
    y = df[TARGET]
    schemes = {"stratified": None, "grouped by ticket": df["Ticket"]}
    rows = []
    for scheme, groups in schemes.items():
        for seed in seeds:
            for fold, (tr, va) in enumerate(splits(y, groups, seed)):
                for step in steps:
                    X = df[step.columns]
                    m = make_model(step).fit(X.iloc[tr], y.iloc[tr])
                    proba = m.predict_proba(X.iloc[va])[:, 1]
                    rows.append({
                        "step": step.name, "scheme": scheme, "seed": seed,
                        "fold": fold,
                        "accuracy": accuracy_score(y.iloc[va], proba >= 0.5),
                        "roc_auc": roc_auc_score(y.iloc[va], proba),
                    })
    return pd.DataFrame(rows)


def deltas(scores: pd.DataFrame, against: str = "baseline",
           scheme: str = "grouped by ticket") -> pd.DataFrame:
    """Per step: mean score, and the change measured fold by fold (paired).

    `against="baseline"` compares every step with step 0; `against="previous"`
    compares each step with the one before it, which is what decides whether that
    step's idea is kept.

    Look at the paired difference. Fold-to-fold std of accuracy is about
    0.02-0.03, so two means a point apart could be noise; the std of the paired
    difference (same fold, two models) is smaller and says whether the gain is
    consistent.
    """
    s = scores[scores["scheme"] == scheme].set_index(["seed", "fold", "step"])
    wide = s[["accuracy", "roc_auc"]].unstack("step")
    order = list(dict.fromkeys(scores["step"]))
    out = []
    for i, name in enumerate(order):
        ref = order[0] if against == "baseline" else order[max(i - 1, 0)]
        d_acc = wide[("accuracy", name)] - wide[("accuracy", ref)]
        d_auc = wide[("roc_auc", name)] - wide[("roc_auc", ref)]
        out.append({
            "step": name,
            "accuracy": wide[("accuracy", name)].mean(),
            "roc_auc": wide[("roc_auc", name)].mean(),
            "d_accuracy": d_acc.mean(), "d_accuracy_std": d_acc.std(),
            "d_roc_auc": d_auc.mean(), "d_roc_auc_std": d_auc.std(),
            # better / same / worse on accuracy, out of all folds
            "folds_acc_b/s/w": f"{int((d_acc > 0).sum())}/{int((d_acc == 0).sum())}"
                               f"/{int((d_acc < 0).sum())}",
        })
    return pd.DataFrame(out).set_index("step")


def leak_gap(scores: pd.DataFrame) -> pd.DataFrame:
    """Stratified minus grouped mean, per step."""
    m = scores.groupby(["step", "scheme"], sort=False)[["accuracy", "roc_auc"]].mean()
    m = m.unstack("scheme")
    order = list(dict.fromkeys(scores["step"]))
    gap = pd.DataFrame({
        "accuracy_gap": m[("accuracy", "stratified")] - m[("accuracy", "grouped by ticket")],
        "roc_auc_gap": m[("roc_auc", "stratified")] - m[("roc_auc", "grouped by ticket")],
    })
    return gap.loc[order]


def accuracy_by_title(df: pd.DataFrame, steps=STEPS[:2], seed: int = 0) -> pd.DataFrame:
    """Out-of-fold accuracy per title (grouped CV, one seed), for the first steps.

    Used to check *where* the title feature helps rather than just that it does.
    """
    y = df[TARGET]
    out = {}
    for step in steps:
        pred = np.empty(len(df), dtype=int)
        X = df[step.columns]
        for tr, va in splits(y, df["Ticket"], seed):
            m = make_model(step).fit(X.iloc[tr], y.iloc[tr])
            pred[va] = m.predict_proba(X.iloc[va])[:, 1] >= 0.5
        out[step.name] = pd.Series(pred == y.to_numpy()).groupby(
            df["Title"].to_numpy()).mean()
    t = pd.DataFrame(out)
    t.insert(0, "passengers", df["Title"].value_counts())
    return t.rename_axis("title")


def build_report(df: pd.DataFrame, scores: pd.DataFrame) -> str:
    from .eda import _md

    d = deltas(scores)
    prev = deltas(scores, against="previous")
    by_title = accuracy_by_title(df)
    gap = leak_gap(scores)
    n_folds = len(scores) // (2 * len(d))  # folds per step per scheme

    def bsw(row, i):  # one of better / same / worse from "b/s/w"
        return row["folds_acc_b/s/w"].split("/")[i]

    s = ["# Iterations\n",
         "Generated by `python -m titanic.iterate`. Don't edit by hand; rerun the "
         "script.\n",
         f"Same CV as the baseline: 5-fold, {len(SEEDS)} seeds, grouped by ticket, "
         f"{len(df)} passengers. Each step adds to the one above it. `d_` columns "
         "are the change computed fold by fold (paired), with the std of that "
         "paired difference. `folds_acc_b/s/w` counts the folds where the step was "
         "better / the same / worse on accuracy.\n",
         "## Each step vs the baseline\n",
         _md(d) + "\n",
         "## Each step vs the step before it\n",
         _md(prev) + "\n",
         "## Where the title helps\n",
         "Out-of-fold accuracy by title, grouped CV, seed 0:\n",
         _md(by_title) + "\n",
         "## Leak gap per step\n",
         "Stratified minus grouped. If a feature lets the model recognise ticket "
         "groups, this should grow.\n",
         _md(gap, floatfmt="{:+.3f}") + "\n"]

    ti, fa, ca, hg = (prev.loc[n] for n in
                      ["+ title", "+ family", "+ cabin flag", "boosted trees"])
    s.append("## What I kept\n")
    s.append(f"- Title: kept. {ti.d_accuracy:+.3f} accuracy and {ti.d_roc_auc:+.3f} "
             f"AUC, better on {bsw(ti, 0)} of {n_folds} folds. More than half of it is boys: "
             "accuracy on \"Master\" passengers goes from "
             f"{by_title.loc['Master', 'baseline']:.2f} to "
             f"{by_title.loc['Master', '+ title']:.2f}. Without the title the "
             "model mostly treats boys as men, probably because Age enters "
             "linearly: being 5 instead of 30 isn't enough to outweigh being "
             "male. And 4 of the 40 "
             "boys have no age at all.\n")
    s.append(f"- Family band and per-person fare: kept, but the evidence is weak. "
             f"{fa.d_accuracy:+.3f} accuracy (paired std {fa.d_accuracy_std:.3f}) and "
             f"{fa.d_roc_auc:+.3f} AUC, better/same/worse on {fa['folds_acc_b/s/w']} "
             "folds. I keep it because per-person fare fixes a known problem with "
             "the Fare column (see the EDA) and the band fits a shape a linear "
             "model can't get from SibSp and Parch. The score alone wouldn't "
             "justify it.\n")
    s.append(f"- Cabin flag: kept, small. {ca.d_accuracy:+.3f} accuracy, "
             f"{ca.d_roc_auc:+.3f} AUC, better/same/worse on {ca['folds_acc_b/s/w']} "
             "folds. Most folds don't change. That fits the EDA: a recorded cabin "
             "is mostly a stand-in for 1st class, which the model already has.\n")
    s.append(f"- Boosted trees: not kept. On the same columns they score "
             f"{hg.d_accuracy:+.3f} accuracy and {hg.d_roc_auc:+.3f} AUC against "
             f"logistic regression, worse on {bsw(hg, 2)} of {n_folds} folds. "
             "They also have the largest leak gap "
             f"({gap.loc['boosted trees', 'accuracy_gap']:+.3f} accuracy, "
             f"{gap.loc['boosted trees', 'roc_auc_gap']:+.3f} AUC), which the "
             "baseline report expected from a more flexible model. Plain CV would "
             "have overstated them a little more than the linear model, though "
             "the gap is small next to the fold-to-fold std.\n")
    best = d.loc["+ cabin flag"]
    s.append("Going forward the model is logistic regression on the step-3 columns: "
             f"{best.accuracy:.3f} accuracy and {best.roc_auc:.3f} AUC on grouped CV. "
             "For comparison, the sex rule gets 0.787 and 0.767.\n")
    return "\n".join(s)


def main(scores: pd.DataFrame | None = None) -> Path:
    df = prepare(load())
    if scores is None:
        scores = evaluate(df)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "iterate.md"
    out.write_text(build_report(df, scores), encoding="utf-8")
    print(deltas(scores).round(3).to_string())
    print(deltas(scores, against="previous").round(3).to_string())
    print(leak_gap(scores).round(3).to_string())
    return out


if __name__ == "__main__":
    path = main()
    print(f"wrote {path}")
