"""Lookups shared by the HTTP API and the MCP server."""

from medassist.nlu.schemas import UnresolvedItem
from medassist.signals.lookup import CAVEAT

NAME_LIMIT = 200  # longest name or term that is read


def drug_info(p, ingredient):
    """How a name resolves, its classes, the label page and the number of interaction pairs."""
    got = p.normalizer.drug(ingredient[:NAME_LIMIT])
    if isinstance(got, UnresolvedItem):
        return {"query": ingredient, "status": "unresolved", "candidates": got.candidates,
                "question": got.question}  # fmt: skip
    key = got.set_key
    chunks = [c for k in p.ddi.label_keys(key) for c in p.ddi.labels.chunks(k)]
    pairs = p.ddi.con.execute(
        "select count(*) from pairs where ing_a = ? or ing_b = ?", [key, key]
    ).fetchone()[0]
    return {"query": ingredient, "status": "resolved", "ingredient": key, "match": got.match,
            "confidence": got.confidence, "rxcui": got.rxcuis, "question": got.question,
            "classes": [{"type": t, "name": n} for t, n in p.ddi.classes.classes_of(key)],
            "label": ({"set_id": chunks[0]["set_id"], "url": chunks[0]["url"],
                       "effective_time": chunks[0]["effective_time"]} if chunks else None),
            "ddinter_pairs": pairs}  # fmt: skip


def signal_info(p, ingredient, reaction=None, limit=10, screened_only=True):
    """Reported-event statistics (FAERS) for an ingredient; None if the table is not built."""
    if p.signals is None:
        return None
    got = p.normalizer.drug(ingredient[:NAME_LIMIT])
    if isinstance(got, UnresolvedItem):
        return {"query": ingredient, "status": "unresolved", "question": got.question}
    limit = max(1, min(limit, 100))
    if reaction:
        row = p.signals.pair(got.set_key, reaction[:NAME_LIMIT])
        rows = [row] if row else []
    else:
        rows = p.signals.top(got.set_key, limit, screened_only)
    return {"query": ingredient, "status": "resolved", "ingredient": got.set_key,
            "period": p.signals.meta.get("period"), "caveat": CAVEAT, "signals": rows}  # fmt: skip
