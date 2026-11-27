# Titanic Survival — a defensible classification pipeline

Predicting passenger survival on the Titanic ([Kaggle](https://www.kaggle.com/competitions/titanic))
— done the honest way: a clean, leakage-safe pipeline with validation you can trust,
not a leaderboard hack.

> **Status: 🏗️ in progress.** This repo is built incrementally. See the roadmap below
> for what's done and what's next.

## Why this project

The Titanic dataset is small and famous, which makes it the right place to show
*how I think* rather than how high I can push a score: careful validation, honest
metrics, and features chosen for reasons I can explain.

## The plan

| Stage | What | Status |
|---|---|---|
| Scaffold | Project structure, env, data loader, tests | ✅ done |
| Data & EDA | Load, validate, and honestly explore the data | ⬜ next |
| Baseline | A simple, correct model + a metric that fits | ⬜ |
| Iterate | Features & models, each with a *reason* | ⬜ |
| Test & document | Reproducible from a clean clone | ⬜ |

## Project structure

```
titanic-survival-ml/
├── src/titanic/        # the package: data loading, features, modeling
├── notebooks/          # exploratory analysis (narrative EDA)
├── tests/              # pytest — keeps the pipeline honest
├── data/               # raw data (gitignored; see data/README.md)
└── requirements.txt
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                               # run the tests
```

Then download the data (see [`data/README.md`](data/README.md)) and start from
`notebooks/`.

## Approach notes

Decisions and the reasoning behind them are recorded as the project grows, so the
whole thing stays explainable end to end.

---
*Part of my ML portfolio. Built in the open, one honest step at a time.*
