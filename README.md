# Titanic Survival

Predicting which passengers survived the Titanic, using the 891 labeled passengers
from the classic [Kaggle dataset](https://www.kaggle.com/competitions/titanic).

The dataset is small and well known, so the score matters less than the workflow,
which I can explain step by step: EDA, a baseline next to simple
rules, cross-validation grouped by ticket so passengers travelling together don't
end up on both sides of a split, and feature changes kept or dropped based on
paired fold-by-fold comparisons. Accuracy and ROC AUC are both reported.

## Result

Logistic regression on sex, class, age, port, title (Mr/Mrs/Miss/Master/Rare),
family size band, per-person fare and a cabin-recorded flag. On 5-fold CV grouped
by ticket, repeated over 5 seeds:

| | Accuracy | ROC AUC |
|---|---|---|
| Predict "died" for everyone | 0.616 | 0.500 |
| Women survive, men don't | 0.787 | 0.767 |
| Baseline logistic regression | 0.791 | 0.851 |
| Final logistic regression | 0.829 | 0.872 |

Most of the gain over the baseline (+0.029 of +0.038 accuracy) comes from one
feature, the title, and most of that from boys: accuracy on the 40 "Master"
passengers goes from 0.53 to 0.95. Gradient boosting on the same columns scored
0.823 / 0.863. The
sections below go through each step; [Limitations](#limitations) covers what these
numbers don't show.

## Layout

```
titanic-survival-ml/
├── src/titanic/        # data loading, features, EDA/baseline/iterate scripts
├── reports/            # generated reports + figures (rerun the scripts, don't edit)
├── tests/              # pytest: synthetic-data unit tests + real-data checks
├── data/               # raw CSV, gitignored; see data/README.md
├── notebooks/          # empty; the analysis lives in the scripts so it reruns
└── requirements.txt    # ranges; requirements-lock.txt has the exact versions
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt   # exact versions; requirements.txt has ranges
pytest
```

`pytest` runs two kinds of tests. Most use small synthetic frames and need no
data. The ones in `tests/test_reproduce.py` (marked `data`) download the CSV and
check that the scores quoted below still come out of the code, to within 0.002.
Offline, skip them with `pytest -m "not data"`. CI runs the full set on every push.

I checked reproduction (on Windows, Python 3.13) by cloning the repo into an empty
directory, installing `requirements-lock.txt` into a new venv and rerunning the
three report scripts.
`reports/` came out byte-for-byte identical to what's committed, figures included.

The data downloads automatically on first use (a public mirror of the Titanic set);
see [`data/README.md`](data/README.md) for details.

## What the data looks like

```bash
cd src && python -m titanic.eda
```

This writes [`reports/eda.md`](reports/eda.md) and the figures next to it. The short
version:

- 891 passengers, 38.4% survived. Predicting "died" for everyone gets 61.6%.
- Sex and class are the biggest splits: 74% of women survived vs 19% of men, and
  63% of 1st class vs 24% of 3rd. "Women survive, men don't" alone scores 78.7%
  accuracy.
- Cabin is missing for 77% of rows, nearly all of them 2nd and 3rd class. Age is
  missing for 20%, more often in 3rd class, and passengers with no
  recorded age survived less (29% vs 41%).
- `Fare` is per ticket, repeated for everyone on it, not per person.
- 344 passengers share a ticket with someone else, and people on the same
  ticket share an outcome more often than chance would give. The baseline will
  compare plain stratified CV with CV grouped by ticket to see how much that
  inflates the score.

## Baseline

```bash
cd src && python -m titanic.baseline
```

Logistic regression on Age, SibSp, Parch, Fare, Pclass, Sex and Embarked, with
imputation, scaling and encoding inside a sklearn `Pipeline`. 5-fold CV, repeated
over 5 seeds. Grouped CV keeps everyone on a ticket in the same fold. Full output is in
[`reports/baseline.md`](reports/baseline.md).

| Model (grouped by ticket) | Accuracy | ROC AUC |
|---|---|---|
| Predict "died" for everyone | 0.616 | 0.500 |
| Women survive, men don't | 0.787 | 0.767 |
| Logistic regression | 0.791 ± 0.023 | 0.851 ± 0.032 |

The model is only 0.4 points above the sex rule on accuracy, but it ranks
passengers much better (AUC 0.85 vs 0.77). The two agree on about 92% of
passengers. Plain stratified CV scores the model 0.3 points higher than grouped CV
on both accuracy and AUC, which is small. Fare is per ticket, so the features do
carry some ticket identity, but a linear model can't do much with it. Grouped CV is
the number I'll report from here on, because the next features (ticket group size,
titles, family) and more flexible models are where the leak could matter.


## Iterations

```bash
cd src && python -m titanic.iterate
```

Each step adds one change to the step before it and is scored on the same
grouped-CV folds as the baseline. The new columns are built in
[`src/titanic/features.py`](src/titanic/features.py). Full tables, including
fold-by-fold comparisons, are in [`reports/iterate.md`](reports/iterate.md).

| Step (grouped by ticket) | Accuracy | ROC AUC | vs previous step, accuracy |
|---|---|---|---|
| Baseline logistic regression | 0.791 | 0.851 | |
| + title (Mr/Mrs/Miss/Master/Rare) | 0.820 | 0.867 | +0.029, better on 22 of 25 folds |
| + family band, per-person fare | 0.825 | 0.871 | +0.005, 14 better / 7 worse |
| + cabin recorded flag | 0.829 | 0.872 | +0.004, 13 better / 2 worse |
| Gradient boosting, same columns | 0.823 | 0.863 | -0.006, 9 better / 14 worse |

- Title is the one change that clearly helps. More than half of the gain is
  boys: out-of-fold accuracy on the 40 "Master" passengers goes from 0.53 to
  0.95 (17 more right, seed 0). Before that, the model treated most boys as men.
- Family band and per-person fare are a small, noisy gain. I kept them because
  they fix things the EDA flagged (fare is per ticket; survival rises and then
  falls with family size), not because the score proves they help.
- The cabin flag barely moves anything, probably because it mostly stands in
  for 1st class.
- Gradient boosting (shallow trees, settings fixed up front, not tuned) did
  slightly worse than logistic regression on the same columns. It also had the
  biggest gap between plain and grouped CV (+0.008 accuracy, +0.012 AUC), so
  plain CV would have overstated it the most, though the gap is small.

`TicketSize` (used for per-person fare) counts passengers per ticket over the
whole table, not just the training fold. It doesn't use `Survived`, and under
grouped CV a fold-only count would be 1 for every validation passenger. The
docstring in `features.py` has the reasoning.

The model from here on is logistic regression with title, family band,
per-person fare and the cabin flag: 0.829 accuracy and 0.872 AUC on grouped CV.

## Limitations

- **No held-out test set.** Every number above is cross-validation on the same 891
  rows that I used for EDA and for choosing features. I made those choices by
  looking at these folds, so the final 0.829 is probably a little optimistic. The
  Kaggle test file has no labels, and I didn't submit to the leaderboard.
- **Small data, noisy differences.** Fold-to-fold std of accuracy is about 0.02,
  and with ~180 passengers per fold one passenger is about half a point. The title
  gain (+0.029, better on 22 of 25 folds) is larger than the fold noise. The family/fare and cabin gains
  (+0.005 and +0.004) are within noise, so I kept them for other reasons, listed under
  [Iterations](#iterations).
- **Folds across seeds aren't independent.** The 25 folds come from reshuffling the
  same rows, so "better on 22 of 25 folds" overstates how much evidence there is
  compared with 25 separate samples. I use the counts as a rough guide, not as a test.
- **`TicketSize` uses the full table.** It counts passengers per ticket over all 891
  rows, not just the training fold. It uses no labels, and the reasoning is in
  [`features.py`](src/titanic/features.py), but it's a different choice from the
  one the EDA report planned. It also only sees passengers in this file: Kaggle's
  unlabeled test passengers share some of these tickets, so group sizes here are
  undercounts.
- **The tree model got one setting, not a fair search.** Gradient boosting used
  fixed hyperparameters chosen before looking at results. "Logistic regression did
  better" means better than that configuration, not better than any tree model.
- **Not tuned beyond defaults.** Logistic regression uses sklearn's default
  regularization (C=1.0) and a 0.5 cutoff. I didn't check calibration.
- **Survival was correlated within groups; the model predicts one row at a time.** Families
  and ticket groups tended to live or die together. The model gets that only
  through title, family band and fare. A model that used other group members'
  outcomes might score higher, but grouped CV is there to stop those outcomes
  leaking into the score.
- **Historical data.** 891 passengers from one sinking. This is a modelling
  exercise; the model has no use outside this dataset.

