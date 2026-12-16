"""Build the ingredient tables from the label table. Output goes to data/processed/kb/."""

import json
from pathlib import Path

import duckdb
import pandas as pd

from medassist.kb.names import fold, ingredient_set, normalize, set_key, split_combo

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data" / "processed" / "medassist.duckdb"
KB_DIR = ROOT / "data" / "processed" / "kb"
CLASS_TYPES = ["pharm_class_epc", "pharm_class_moa", "pharm_class_cs", "pharm_class_pe"]


def load_openfda_labels(db=DB):
    con = duckdb.connect(str(db), read_only=True)
    cols = "set_id, effective_time, product_type, generic_name, brand_name, substance_name"
    df = con.execute(f"SELECT {cols}, {', '.join(CLASS_TYPES)} FROM labels WHERE has_openfda").df()
    con.close()
    return df


def label_ingredients(row):
    """Ingredient tuple for one label: substance_name first, generic_name if that is empty."""
    parts = [p for p in row.substance_name.split(";") if p.strip()]
    if not parts:
        parts = split_combo(row.generic_name)
    return ingredient_set(parts)


def brand_stems(aliases, sets, min_share=0.8, min_labels=2):
    """First word of multi-word brand names ('tylenol extra strength' -> 'tylenol').

    Kept only when one single-ingredient set holds at least min_share of the stem's support.
    """
    single = set(sets.loc[sets.n_ingredients == 1, "set_key"])
    brands = aliases[(aliases.kind == "brand") & aliases.set_key.isin(single)].copy()
    brands["stem"] = brands.alias.str.split().str[0]
    brands = brands[(brands.alias.str.contains(" ")) & (brands.stem.str.len() >= 4)]
    support = brands.groupby(["stem", "set_key"]).n_labels.sum().reset_index()
    total = support.groupby("stem").n_labels.transform("sum")
    top = support[(support.n_labels / total >= min_share) & (total >= min_labels)]
    return pd.DataFrame(
        {
            "alias": top.stem,
            "alias_norm": top.stem,
            "set_key": top.set_key,
            "kind": "brand_stem",
            "n_labels": top.n_labels,
        }
    )


def build(df):
    df = df.copy()
    df["ingredients"] = [label_ingredients(r) for r in df.itertuples()]
    df = df[df["ingredients"].map(len) > 0]
    df["set_key"] = df["ingredients"].map(set_key)

    sets = (
        df.groupby("set_key")
        .agg(n_labels=("set_id", "count"), n_ingredients=("ingredients", lambda s: len(s.iloc[0])))
        .reset_index()
    )

    rows = []
    for r in df.itertuples():
        for raw in r.generic_name.split(";"):
            if raw.strip():
                rows.append((fold(raw), normalize(raw), r.set_key, "generic"))
        # each substance names one ingredient, not the whole combination the label sells
        for raw in r.substance_name.split(";"):
            if normalize(raw):
                rows.append((fold(raw), normalize(raw), normalize(raw), "generic"))
        for raw in r.brand_name.split(";"):
            if raw.strip():
                rows.append((fold(raw), normalize(raw), r.set_key, "brand"))
    aliases = (
        pd.DataFrame(rows, columns=["alias", "alias_norm", "set_key", "kind"])
        .groupby(["alias", "alias_norm", "set_key", "kind"])
        .size()
        .rename("n_labels")
        .reset_index()
    )
    aliases = pd.concat([aliases, brand_stems(aliases, sets)], ignore_index=True)

    class_rows = []
    for r in df.itertuples():
        for ctype in CLASS_TYPES:
            for name in json.loads(getattr(r, ctype)):
                class_rows.append((r.set_key, ctype.replace("pharm_class_", ""), name))
    classes = (
        pd.DataFrame(class_rows, columns=["set_key", "class_type", "class_name"])
        .groupby(["set_key", "class_type", "class_name"])
        .size()
        .rename("n_labels")
        .reset_index()
    )

    labels = df[["set_id", "set_key", "effective_time", "product_type"]].assign(source="openfda")
    return sets, aliases, classes, labels


def save(tables, out=KB_DIR):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
