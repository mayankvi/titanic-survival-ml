# Data

The raw Titanic data is **not committed** (it's gitignored). Download it from Kaggle
and place the CSVs in `data/raw/`.

## Get the data

**Option A — Kaggle CLI**
```bash
pip install kaggle
kaggle competitions download -c titanic -p data/raw
cd data/raw && unzip titanic.zip
```

**Option B — manual**
Download from https://www.kaggle.com/competitions/titanic/data and put the files here:

```
data/raw/
├── train.csv
├── test.csv
└── gender_submission.csv   (optional, Kaggle's example submission)
```

The loader (`src/titanic/data.py`) validates the schema on load, so a bad or partial
download fails loudly rather than silently.
