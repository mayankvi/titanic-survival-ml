# Data

The raw Titanic CSV is **not committed** (it's gitignored). It downloads
automatically the first time you load the data:

```python
from titanic.data import load
df = load()        # fetches data/raw/titanic.csv on first call, then reads it
```

Or fetch it directly:

```bash
python -m titanic.download     # writes data/raw/titanic.csv
```

## Source

A public mirror of the Titanic dataset
([Data Science Dojo](https://github.com/datasciencedojo/datasets)), which uses the
standard columns (`PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`,
`SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`) for all 891 labeled
passengers. The loader validates the schema on read, so a bad or partial download
fails loudly.
