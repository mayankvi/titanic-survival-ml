"""Engineered features for the iteration step.

Everything here is computed from passenger-list columns (Name, Ticket, SibSp,
Parch, Fare, Cabin). None of it reads `Survived`, so nothing here can leak the
target, whichever rows it's computed over.

One feature needs a note. `TicketSize` counts how many passengers share a ticket
across the whole frame passed in, not just the training fold. Under grouped CV a
validation passenger's ticket never appears in the training rows, so a count fitted
on the training fold would say 1 for every validation passenger. Counting over the
full passenger list is the same information you'd have at prediction time (the
list of who boarded is known before anyone knows who survived). It does mean
the feature depends on which rows are in the frame; `add_features` should be
called once on the full table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Titles with enough passengers to estimate on their own. The rest (Dr, Rev, Col,
# Major, Countess, Jonkheer, ...) are 1-7 people each; they go into "Rare".
COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}
# French and older forms that mean the same as a common title.
TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


def title(name: pd.Series) -> pd.Series:
    """Title from names like "Braund, Mr. Owen Harris" -> "Mr".

    "Master" is the title for boys, so this gives the model a way to tell boys from
    adult men even where Age is missing.
    """
    t = name.str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    t = t.replace(TITLE_ALIASES)
    return t.where(t.isin(COMMON_TITLES), "Rare").rename("Title")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the engineered columns added."""
    out = df.copy()
    out["Title"] = title(df["Name"])
    out["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    out["TicketSize"] = df.groupby("Ticket")["Ticket"].transform("size")
    # Fare is the price of the whole ticket, repeated for everyone on it (see the
    # EDA). Dividing by TicketSize gives something closer to a per-person price.
    out["FarePerPerson"] = df["Fare"] / out["TicketSize"]
    out["HasCabin"] = df["Cabin"].notna().astype(int)
    return out


def family_band(size: pd.Series) -> pd.Series:
    """Alone / small (2-4) / large (5+). Survival isn't monotone in family size:
    30% for people travelling alone, 55-72% for families of 2-4, then 0-33% for
    5 and up. A linear model can't fit that from the raw count, so I band it."""
    return pd.cut(size, bins=[0, 1, 4, np.inf], labels=["alone", "small", "large"]
                  ).astype(str).rename("FamilyBand")
