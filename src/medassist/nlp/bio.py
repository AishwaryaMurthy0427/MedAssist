"""BIO tag helpers and entity-level scoring, shared by training and inference.

Scoring follows the usual chunk rule (the default of seqeval): a span is correct only if its
type and both boundaries match. An I- tag after O or after another type starts a new span.
"""

import re

WORD = re.compile(r"\w+|[^\w\s]")


def spans(tags):
    """(type, start, end) for each entity in a list of BIO tags, end exclusive."""
    out, kind, start = [], None, 0
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, label = tag.partition("-")
        if kind and (prefix in ("O", "B") or label != kind):
            out.append((kind, start, i))
            kind = None
        if prefix in ("B", "I") and kind is None:
            kind, start = label, i
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "support": tp + fn}  # fmt: skip


def entity_scores(gold, pred):
    """Overall and per-type precision, recall and F1 for lists of tag sequences."""
    count = {}
    for g, p in zip(gold, pred, strict=True):
        gs, ps = set(spans(g)), set(spans(p))
        for kind in {s[0] for s in gs | ps}:
            tp, fp, fn = count.setdefault(kind, [0, 0, 0])
            gk = {s for s in gs if s[0] == kind}
            pk = {s for s in ps if s[0] == kind}
            count[kind] = [tp + len(gk & pk), fp + len(pk - gk), fn + len(gk - pk)]
    out = {kind: prf(*c) for kind, c in sorted(count.items())}
    out["overall"] = prf(*(sum(c[i] for c in count.values()) for i in range(3)))
    return out


def words(text):
    """Words and punctuation marks of a text with their character offsets."""
    return [(m.group(), m.start(), m.end()) for m in WORD.finditer(text)]


def mentions(text, word_list, tags):
    """Entity mentions as (type, text, start, end) in characters."""
    out = []
    for kind, a, b in spans(tags):
        start, end = word_list[a][1], word_list[b - 1][2]
        out.append((kind, text[start:end], start, end))
    return out
