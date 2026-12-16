"""How many indexed labels use each word. Used to tell common English from drug names."""

import re
from pathlib import Path

import pandas as pd

from medassist.kb.ingredients import KB_DIR

WORD = re.compile(r"[a-z]+")
COMMON_FRAC = 0.01  # a word in at least this share of labels is treated as common English


def word_fractions(chunks):
    """DataFrame (word, n_labels, frac) from a chunks frame with set_id and text."""
    counts = {}
    for _, group in chunks.groupby("set_id"):
        for w in set(WORD.findall(" ".join(group.text).lower())):
            counts[w] = counts.get(w, 0) + 1
    total = chunks.set_id.nunique()
    df = pd.DataFrame({"word": list(counts), "n_labels": list(counts.values())})
    df["frac"] = df.n_labels / total
    return df.sort_values("word").reset_index(drop=True)


def save(df, folder=KB_DIR):
    Path(folder).mkdir(parents=True, exist_ok=True)
    df.to_parquet(Path(folder) / "word_df.parquet")


class WordStats:
    def __init__(self, frac):
        self.frac = frac

    @classmethod
    def load(cls, folder=KB_DIR):
        path = Path(folder) / "word_df.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `make lexicon` after `make index`")
        df = pd.read_parquet(path)
        return cls(dict(zip(df.word, df.frac, strict=True)))

    def common(self, word):
        return self.frac.get(word, 0.0) >= COMMON_FRAC
