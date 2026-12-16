"""Map DDInter drug names to knowledge-base ingredients and write one row per ingredient pair."""

from pathlib import Path

import duckdb
import pandas as pd

from medassist.kb.ingredients import KB_DIR
from medassist.kb.match import NameIndex

RANK = {"Unknown": 0, "Minor": 1, "Moderate": 2, "Major": 3}
STRICT = {"exact", "alias", "normalized"}
DB = Path(KB_DIR).parent / "medassist.duckdb"


def map_names(names, index):
    """Rows (ddinter_name, ingredient, match). ingredient is None when no strict match was found.

    Only exact, alias and normalised matches to one single ingredient count. A fuzzy match
    never creates an interaction record.
    """
    rows = []
    for name in names:
        m = index.resolve(name)
        ok = m.status == "resolved" and m.match in STRICT and len(m.ingredients) == 1
        rows.append((name, m.ingredients[0] if ok else None, m.match if ok else m.match))
    return pd.DataFrame(rows, columns=["ddinter_name", "ingredient", "match"])


def build_pairs(pairs, mapping):
    """Ingredient-level pairs, one per unordered pair, keeping the highest DDInter level."""
    to_ing = dict(zip(mapping.ddinter_name, mapping.ingredient, strict=True))
    df = pairs.copy()
    df["ing_a"] = df.drug_a.map(to_ing)
    df["ing_b"] = df.drug_b.map(to_ing)
    df = df.dropna(subset=["ing_a", "ing_b"])
    df = df[df.ing_a != df.ing_b].copy()
    lo = df[["ing_a", "ing_b"]].min(axis=1)
    hi = df[["ing_a", "ing_b"]].max(axis=1)
    df["ing_a"], df["ing_b"] = lo, hi
    df["rank"] = df.level.map(RANK)
    df = df.sort_values("rank", ascending=False).drop_duplicates(["ing_a", "ing_b"])
    return df[["ing_a", "ing_b", "level", "id_a", "id_b", "drug_a", "drug_b"]].reset_index(
        drop=True
    )


def run(folder=KB_DIR, db=DB):
    con = duckdb.connect(str(db), read_only=True)
    pairs = con.execute("select * from ddi_pairs").df()
    con.close()
    index = NameIndex.load(folder)
    names = sorted(set(pairs.drug_a) | set(pairs.drug_b))
    mapping = map_names(names, index)
    out = build_pairs(pairs, mapping)
    mapping.to_parquet(Path(folder) / "ddi_name_map.parquet")
    out.to_parquet(Path(folder) / "ddi_ingredient_pairs.parquet")
    return mapping, pairs, out
