# Titanic Survival

Predicting which passengers survived the Titanic, using the classic
[Kaggle dataset](https://www.kaggle.com/competitions/titanic).

I'm using this small, well-known dataset to work through a classification
pipeline: EDA, a baseline, and cross-validation set up so the score isn't inflated
by leakage, scored with accuracy and ROC AUC. I'm not aiming for leaderboard rank.

**Status: work in progress.** The table below tracks what's done.

## Roadmap

| Stage | What | Status |
|---|---|---|
| Scaffold | Project structure, env, data loader, tests | done |
| Data & EDA | Load, validate, explore (missingness, target balance) | done |
| Baseline | A simple model with leakage-safe cross-validation | next |
| Iterate | Features and models, with reasons for each change | — |
| Test & document | Reproducible from a clean clone | — |

## Layout

```
titanic-survival-ml/
├── src/titanic/        # package: data loading, features, modeling
├── notebooks/          # scratch exploration
├── reports/            # generated EDA report + figures
├── tests/              # pytest
├── data/               # raw data (gitignored; see data/README.md)
└── requirements.txt
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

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

