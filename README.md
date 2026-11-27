# Titanic Survival

Predicting which passengers survived the Titanic, using the classic
[Kaggle dataset](https://www.kaggle.com/competitions/titanic).

I'm using this small, well-known dataset to work through a classification pipeline
carefully: EDA, a baseline, cross-validation set up so the score isn't inflated by
leakage, and metrics that fit the problem. The point is the workflow, not the
leaderboard rank.

**Status: work in progress.** The table below tracks what's done.

## Roadmap

| Stage | What | Status |
|---|---|---|
| Scaffold | Project structure, env, data loader, tests | done |
| Data & EDA | Load, validate, explore (missingness, target balance) | next |
| Baseline | A simple model with leakage-safe cross-validation | — |
| Iterate | Features and models, with reasons for each change | — |
| Test & document | Reproducible from a clean clone | — |

## Layout

```
titanic-survival-ml/
├── src/titanic/        # package: data loading, features, modeling
├── notebooks/          # exploratory analysis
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
