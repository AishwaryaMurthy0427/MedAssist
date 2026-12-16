from pathlib import Path

import pandas as pd

from medassist.kb.ingredients import KB_DIR


class ClassIndex:
    def __init__(self, classes):
        self.by_set = {
            key: list(zip(g.class_type, g.class_name, strict=True))
            for key, g in classes.sort_values("n_labels", ascending=False).groupby("set_key")
        }

    @classmethod
    def load(cls, folder=KB_DIR):
        return cls(pd.read_parquet(Path(folder) / "classes.parquet"))

    def classes_of(self, key):
        """FDA classes (type, name) for an ingredient or a ' + ' joined combination.

        A combination gets its own label classes plus those of each single ingredient.
        """
        found = list(self.by_set.get(key, []))
        if " + " in key:
            for part in key.split(" + "):
                found += self.by_set.get(part, [])
        seen = set()
        return [c for c in found if not (c in seen or seen.add(c))]
