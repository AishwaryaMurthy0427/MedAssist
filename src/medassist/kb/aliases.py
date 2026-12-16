from pathlib import Path

import pandas as pd

from medassist.kb.names import fold, normalize, set_key

ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "configs" / "aliases_seed.csv"
COLUMNS = ["alias", "alias_norm", "set_key", "kind", "n_labels"]


def alias_rows(pairs, kind):
    """pairs: iterable of (alias text, set_key)."""
    rows = [(fold(a), normalize(a), key, kind, 1) for a, key in pairs]
    return pd.DataFrame(rows, columns=COLUMNS)


def apply_seeds(aliases, sets, path=SEED):
    """Add the hand-written international names. Returns (aliases, seeds with a missing target)."""
    seed = pd.read_csv(path)
    known = {part for key in sets.set_key for part in key.split(" + ")}
    ok = seed[seed.ingredient.isin(known)]
    missing = seed[~seed.ingredient.isin(known)]
    rows = alias_rows(zip(ok.alias, ok.ingredient, strict=True), "seed")
    return pd.concat([aliases, rows], ignore_index=True), missing


def rxnorm_ingredient_ids(rx, ingredients):
    """Map ingredient name -> RxCUI of the RxNorm ingredient concept, plus its brand names."""
    ids, brands = {}, {}
    for name in ingredients:
        for cand in rx.candidates(name):
            rel = rx.related(cand, "IN BN")
            names = {normalize(n) for _, n in rel.get("IN", [])}
            if name in names:
                rxcui = next(i for i, n in rel["IN"] if normalize(n) == name)
                ids[name] = rxcui
                brands.update({b: n for b, n in rel.get("BN", [])})
                break
    return ids, brands


def rxnorm_brand_sets(rx, brands, known):
    """Look up each brand's own ingredients. Skip brands with an ingredient we do not know."""
    rows = []
    for rxcui, name in brands.items():
        ings = rx.related(rxcui, "IN").get("IN", [])
        keys = sorted({normalize(n) for _, n in ings})
        if keys and all(k in known for k in keys):
            rows.append((name, set_key(keys)))
    return pd.DataFrame(rows, columns=["brand", "set_key"])


def check_seeds(rx, seed, ids):
    """Does RxNorm resolve each seed alias to the same ingredient concept as its target?"""
    out = []
    for r in seed.itertuples():
        target = ids.get(r.ingredient)
        cands = rx.candidates(r.alias)
        if not cands:
            verdict = "alias not found in RxNorm"
        elif target is None:
            verdict = "target has no RxCUI here"
        else:
            verdict = "agree" if target in cands else "disagree"
        out.append((r.alias, r.ingredient, verdict))
    return pd.DataFrame(out, columns=["alias", "ingredient", "rxnorm_check"])
