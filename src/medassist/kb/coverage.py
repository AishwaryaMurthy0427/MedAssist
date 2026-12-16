"""Measure how much of the scope the knowledge base covers."""

from collections import Counter

import pandas as pd

from medassist.kb.classes import ClassIndex
from medassist.kb.ingredients import KB_DIR
from medassist.kb.match import NameIndex


def scope_coverage(scope, index, classes, label_sets_openfda, label_sets_any):
    """scope: frame with an 'ingredient' column. Label sets are sets of set_key strings."""
    results = [index.resolve(name) for name in scope.ingredient]
    by_status = Counter("resolved" if m.status == "resolved" else m.match for m in results)
    resolved = [m for m in results if m.status == "resolved"]
    keys = sorted({m.set_key for m in resolved})
    return {
        "scope_names": len(scope),
        "resolved_names": len(resolved),
        "status": dict(by_status),
        "match_types": dict(Counter(m.match for m in resolved)),
        "ingredient_sets": len(keys),
        "with_openfda_label": sum(k in label_sets_openfda for k in keys),
        "with_any_label": sum(k in label_sets_any for k in keys),
        "with_class": sum(bool(classes.classes_of(k)) for k in keys),
        "unresolved": [m.query for m in results if m.status != "resolved"],
    }


def run(scope_csv, folder=KB_DIR):
    labels = pd.read_parquet(folder / "label_ingredients.parquet")
    openfda = set(labels.loc[labels.source == "openfda", "set_key"])
    return scope_coverage(
        pd.read_csv(scope_csv),
        NameIndex.load(folder),
        ClassIndex.load(folder),
        openfda,
        set(labels.set_key),
    )
