import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from medassist.kb.ingredients import KB_DIR
from medassist.kb.names import fold, normalize, set_key, split_combo

FUZZY_ACCEPT = 92  # at or above: accepted, but flagged for confirmation
FUZZY_SUGGEST = 80  # between this and FUZZY_ACCEPT: ask "did you mean"
FUZZY_MARGIN = 4  # accepted only if the next different ingredient scores this much lower
MIN_FUZZY_LEN = 6
KIND_CONFIDENCE = {"generic": 0.98, "seed": 0.98, "brand": 0.97, "brand_stem": 0.9, "rxnorm": 0.95,
                   "fr_brand": 0.9}  # fmt: skip


@dataclass
class Match:
    query: str
    status: str = "unresolved"  # resolved | unresolved
    ingredients: tuple = ()
    match: str = "unknown"  # exact | alias | normalized | fuzzy | ambiguous | unknown
    confidence: float = 0.0
    candidates: list = field(default_factory=list)
    question: str | None = None
    source: str | None = None  # "french" when the name came from the French medicine database

    @property
    def set_key(self):
        return set_key(self.ingredients) if self.ingredients else None


def _ask_unknown(query):
    return f"I do not recognise '{query}'. Please check the spelling or give the generic name."


def _ask_choice(query, names):
    return f"Did you mean {' or '.join(names)} when you wrote '{query}'?"


class NameIndex:
    def __init__(self, sets, aliases):
        self.sets = set(sets.set_key)
        self.names = {part for key in self.sets for part in key.split(" + ")}
        self.by_fold = self._index(aliases, "alias")
        self.by_norm = self._index(aliases, "alias_norm")
        self.fuzzy_keys = sorted(set(self.by_norm) | self.names)

    @classmethod
    def load(cls, folder=KB_DIR, french=None):
        """french: add the French brand bridge if built (default: env MEDASSIST_FRENCH_BRANDS=1)."""
        folder = Path(folder)
        aliases = pd.read_parquet(folder / "aliases.parquet")
        if french is None:
            french = os.environ.get("MEDASSIST_FRENCH_BRANDS") == "1"
        bridge = folder / "bdpm_brands.parquet"
        if french and bridge.exists():
            aliases = pd.concat([aliases, pd.read_parquet(bridge)], ignore_index=True)
        return cls(pd.read_parquet(folder / "ingredient_sets.parquet"), aliases)

    @staticmethod
    def _index(aliases, column):
        index = {}
        for r in aliases.itertuples():
            entry = index.setdefault(getattr(r, column), {})
            entry[r.set_key] = max(entry.get(r.set_key, (0, "")), (r.n_labels, r.kind))
        return index

    def resolve(self, query):
        q = fold(query)
        if not q:
            return Match(query, question=_ask_unknown(query))
        strict = self._strict(query, q)
        if strict:
            return strict
        parts = split_combo(query)
        if len(parts) > 1:
            return self._resolve_combo(query, parts)
        return self._fuzzy(query, normalize(q))

    def strict_entries(self, query):
        """Sets that an exact, alias or normalised lookup finds: {set_key: (n_labels, kind)}.

        An ingredient name found directly has kind "name" and n_labels 0. Empty if nothing matches.
        """
        q = fold(query)
        if q in self.names:
            return {q: (0, "name")}
        found = self.by_fold.get(q)
        if found:
            return dict(found)
        qn = normalize(q)
        if qn in self.names:
            return {qn: (0, "name")}
        return dict(self.by_norm.get(qn, {}))

    def _strict(self, query, q):
        """Exact, alias or normalised match; None if there is none."""
        if q in self.names:
            return self._done(query, q, "exact", 1.0)
        found = self.by_fold.get(q)
        if found:
            return self._from_aliases(query, found, "alias")
        qn = normalize(q)
        if qn in self.names:
            return self._done(query, qn, "normalized", 0.95)
        found = self.by_norm.get(qn)
        if found:
            return self._from_aliases(query, found, "normalized")
        return None

    def _resolve_combo(self, query, parts):
        found = [self.resolve(p) for p in parts]
        bad = [m for m in found if m.status != "resolved"]
        if bad:
            first = bad[0]
            return Match(
                query, match=first.match, candidates=first.candidates, question=first.question
            )
        ingredients = tuple(sorted({i for m in found for i in m.ingredients}))
        order = ["exact", "alias", "normalized", "fuzzy"]
        weakest = max((m.match for m in found), key=order.index)
        needs = next((m.question for m in found if m.question), None)
        source = "french" if any(m.source for m in found) else None
        return Match(query, "resolved", ingredients, weakest, min(m.confidence for m in found),
                     question=needs, source=source)  # fmt: skip

    def _done(self, query, key, how, confidence):
        return Match(query, "resolved", tuple(key.split(" + ")), how, confidence)

    def _from_aliases(self, query, found, label):
        if len(found) == 1:
            key, (_, kind) = next(iter(found.items()))
            conf = KIND_CONFIDENCE.get(kind, 0.9)
            if label == "normalized":
                conf = min(conf, 0.95)
            done = self._done(query, key, label if label == "normalized" else "alias", conf)
            done.source = "french" if kind == "fr_brand" else None
            return done
        own = normalize(query)
        if (
            own in found
        ):  # a generic-looking name that some combinations also use: the plain ingredient wins
            return self._done(query, own, "normalized", 0.95)
        ranked = sorted(found, key=lambda k: -found[k][0])[:3]
        return Match(
            query, match="ambiguous", candidates=ranked, question=_ask_choice(query, ranked)
        )

    def _fuzzy(self, query, qn):
        if len(qn) < MIN_FUZZY_LEN:
            return Match(query, question=_ask_unknown(query))
        hits = process.extract(
            qn, self.fuzzy_keys, scorer=fuzz.ratio, score_cutoff=FUZZY_SUGGEST, limit=8
        )
        best = {}  # best score per ingredient set
        for key, score, _ in hits:
            for set_name in self._sets_for(key):
                best[set_name] = max(best.get(set_name, 0), score)
        ranked = sorted(best.items(), key=lambda x: -x[1])
        if not ranked:
            return Match(query, question=_ask_unknown(query))
        names = [n for n, _ in ranked[:3]]
        top, top_score = ranked[0]
        gap = top_score - (ranked[1][1] if len(ranked) > 1 else 0)
        if top_score >= FUZZY_ACCEPT and gap >= FUZZY_MARGIN and top[0] == qn[0]:
            match = self._done(query, top, "fuzzy", round(top_score / 100, 2))
            match.question = f"I read '{query}' as {top}. Please confirm."
            return match
        return Match(query, match="fuzzy", candidates=names, question=_ask_choice(query, names))

    def _sets_for(self, key):
        found = self.by_norm.get(key, {})
        if key in self.names:
            return [key]
        return list(found)

    def resolve_all(self, names):
        return [self.resolve(n) for n in names]
