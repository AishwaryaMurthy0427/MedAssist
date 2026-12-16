"""Build data/processed/kb/ from the DuckDB label table.

Pass --rxnorm to refresh the RxNorm lookups (slow the first time, cached after).
Pass --reuse-fallback to keep the text-match labels from the last run (they take minutes).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medassist.kb import aliases as A  # noqa: E402
from medassist.kb import conditions as C  # noqa: E402
from medassist.kb import fallback as F  # noqa: E402
from medassist.kb import ingredients as I  # noqa: E402
from medassist.kb.names import FORMS, METALS, SALTS, normalize  # noqa: E402
from medassist.kb.rxnorm import RxNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KB = I.KB_DIR


def scope_singles(sets):
    scope = pd.read_csv(ROOT / "configs" / "scope_ingredients.csv")
    names = {normalize(n) for n in scope.ingredient}
    return sorted(k for k in sets.set_key if " + " not in k and k in names)


def scope_only_names(sets):
    """Scope names missing from the openfda-labelled labels; other labels may carry them."""
    scope = pd.read_csv(ROOT / "configs" / "scope_ingredients.csv")
    known = {n for k in sets.set_key for n in k.split(" + ")}
    names = {normalize(n) for n in scope.ingredient}
    junk = SALTS | METALS | FORMS
    return {
        n for n in names - known - junk if len(n) >= F.MIN_NAME_LEN and n.isalpha()
    }  # one plain word: phrases like "film coated" or "200mg" are not ingredients


def add_text_match_sets(sets, fb, extra):
    """Ingredient sets found only through label text, when they include a scope-only name."""
    if "source" not in sets.columns:
        sets = sets.assign(source="openfda")
    counts = fb.groupby("set_key").size().rename("n_labels").reset_index()
    keep = counts[counts.set_key.map(lambda k: any(p in extra for p in k.split(" + ")))]
    keep = keep[~keep.set_key.isin(sets.set_key)]
    rows = keep.assign(
        n_ingredients=keep.set_key.map(lambda k: len(k.split(" + "))), source="text_match"
    )
    return pd.concat([sets, rows], ignore_index=True)


def run_rxnorm(sets):
    rx = RxNorm()
    ingredients = scope_singles(sets)
    print("rxnorm: ingredients to look up", len(ingredients), flush=True)
    ids, brands = A.rxnorm_ingredient_ids(rx, ingredients)
    print("rxnorm: ingredients found", len(ids), "brand concepts", len(brands), flush=True)
    known = {n for k in sets.set_key for n in k.split(" + ")}
    brand_sets = A.rxnorm_brand_sets(rx, brands, known)
    seed_check = A.check_seeds(rx, pd.read_csv(A.SEED), ids)
    pd.DataFrame(sorted(ids.items()), columns=["ingredient", "rxcui"]).to_parquet(
        KB / "rxnorm_ingredients.parquet"
    )
    brand_sets.to_parquet(KB / "rxnorm_brands.parquet")
    seed_check.to_parquet(KB / "seed_check.parquet")
    print("rxnorm: brand rows", len(brand_sets), "api calls", rx.calls)


def main():
    KB.mkdir(parents=True, exist_ok=True)
    df = I.load_openfda_labels()
    sets, aliases, classes, labels = I.build(df)

    if "--rxnorm" in sys.argv:
        I.save({"ingredient_sets": sets}, KB)
        run_rxnorm(sets)

    aliases, missing_seeds = A.apply_seeds(aliases, sets)
    if missing_seeds.size:
        print("seed targets not found in labels:", missing_seeds.values.tolist())
    rx_brands = KB / "rxnorm_brands.parquet"
    if rx_brands.exists():
        b = pd.read_parquet(rx_brands)
        aliases = pd.concat(
            [aliases, A.alias_rows(zip(b.brand, b.set_key, strict=True), "rxnorm")],
            ignore_index=True,
        )

    cached = KB / "label_ingredients.parquet"
    if "--reuse-fallback" in sys.argv and cached.exists():
        old = pd.read_parquet(cached)
        fb = old[old.source == "text_match"]
    else:
        fb = pd.DataFrame(
            F.fallback_labels(I.DB, F.vocabulary(sets) | scope_only_names(sets)),
            columns=["set_id", "set_key", "effective_time", "product_type", "source"],
        )
    sets = add_text_match_sets(sets, fb, scope_only_names(sets))
    labels = pd.concat([labels, fb], ignore_index=True)
    I.save(
        {
            "ingredient_sets": sets,
            "aliases": aliases,
            "classes": classes,
            "label_ingredients": labels,
        },
        KB,
    )

    mesh = sorted((ROOT / "data" / "raw" / "mesh").glob("*/desc*.xml"))[-1]
    conditions = C.parse_mesh(mesh)
    conditions.to_parquet(KB / "conditions.parquet", index=False)
    print("sets", len(sets), "aliases", len(aliases), "classes", len(classes))
    print(
        "labels openfda",
        len(labels) - len(fb),
        "text_match",
        len(fb),
        "conditions",
        len(conditions),
    )


if __name__ == "__main__":
    main()
