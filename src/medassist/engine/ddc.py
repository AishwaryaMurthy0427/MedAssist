"""Drug-condition engine: does the label of a drug name the patient's condition?

Gating by section decides the class of a hit. No model scores or rewrites the text.
"""

import re

from medassist.engine.flags import SEVERITY_ORDER, Evidence, Flag
from medassist.engine.labels import date_text, phrase_regex, sentence_around
from medassist.index.sections import (
    BOXED,
    CONTRA,
    DDI,
    GER,
    HEPATIC,
    LACT,
    OTHER,
    PED,
    PREG,
    RENAL,
    WARN,
)

# hit class -> (section types, severity). The label does not grade a warning, the section does.
CLASSES = {
    "CONTRAINDICATED": ((CONTRA,), "SERIOUS"),
    "BOXED": ((BOXED,), "SERIOUS"),
    "WARNING": ((WARN,), "MODERATE"),
    "MENTION": ((DDI, PREG, LACT, PED, GER, RENAL, HEPATIC, OTHER), "MINOR"),
}
SECTION_CLASS = {s: c for c, (secs, _) in CLASSES.items() for s in secs}
CLASS_ORDER = ["CONTRAINDICATED", "BOXED", "WARNING", "MENTION"]
SCANNED = tuple(SECTION_CLASS)
MIN_TERM = 5  # single-word synonyms shorter than this are left out (acronyms, short words)
NEGATION = re.compile(
    r"\b(?:no (?:dose|clinically|evidence|increase|effect|interaction|significant)"
    r"|without|unaffected|not (?:been )?(?:established|studied|evaluated|affected))",
    re.I,
)
LEVELS = ["LOW", "MEDIUM", "HIGH"]
ACTION = "Discuss {drug} with your pharmacist or prescriber, and mention {condition}."


def lower(confidence):
    return LEVELS[max(0, LEVELS.index(confidence) - 1)]


class ConditionTerms:
    """Regexes for a condition: the input and MeSH name, entry terms, and broader terms."""

    def __init__(self, conditions, synonyms=True, broader=True, broader_levels=3):
        self.conditions, self.use_syn = conditions, synonyms
        self.use_broader, self.levels = broader, broader_levels
        self._cache = {}

    @staticmethod
    def _forms(term):
        """A MeSH inverted name such as "Lung Diseases, Obstructive" also reads the other way."""
        parts = [p.strip() for p in term.split(",")]
        return [term] + ([" ".join(reversed(parts))] if len(parts) == 2 else [])

    def _usable(self, term):
        words = term.split()
        return len(words) > 1 or len(term) >= MIN_TERM

    def terms(self, ref):
        """(direct terms, broader terms) as lists of strings for a ConditionRef."""
        key = (ref.ui, ref.input)
        if key not in self._cache:
            direct = [ref.name, ref.input]
            if self.use_syn:
                direct += self.conditions.synonyms(ref.ui)
            direct = [f for t in direct if t for f in self._forms(t)]
            direct = list(dict.fromkeys(t for t in direct if self._usable(t)))
            wide = []
            if self.use_broader:
                wide = [
                    f for t in self.conditions.broader(ref.ui, self.levels) for f in self._forms(t)
                ]
                wide = [t for t in wide if self._usable(t)]
            self._cache[key] = (direct, wide)
        return self._cache[key]

    def patterns(self, ref):
        direct, wide = self.terms(ref)
        build = lambda ts: (  # noqa: E731
            re.compile("|".join(phrase_regex(t) for t in ts), re.I) if ts else None
        )
        return build(direct), build(wide)


class DrugConditionEngine:
    def __init__(self, labels, condition_terms, snapshots=None):
        self.labels, self.terms = labels, condition_terms
        self.snap = snapshots or {}
        self._rx = {}

    def _patterns(self, ref):
        key = (ref.ui, ref.input)
        if key not in self._rx:
            self._rx[key] = self.terms.patterns(ref)
        return self._rx[key]

    def label_keys(self, key):
        if self.labels.has_label(key):
            return [key]
        return [p for p in key.split(" + ") if self.labels.has_label(p)]

    def hits(self, drug_key, ref, allowed=None):
        """Matches in the drug's label: list of (class, via, chunk, quote, text), best first.

        allowed is an optional set of chunk ids; chunks outside it are skipped. It is used to
        measure retrieval followed by gating against a scan of every chunk of the label.
        """
        direct, wide = self._patterns(ref)
        found, seen = [], set()
        for lk in self.label_keys(drug_key):
            for c in self.labels.chunks(lk):
                klass = SECTION_CLASS.get(c["section"])
                if klass is None or (allowed is not None and c["chunk_id"] not in allowed):
                    continue
                for via, rx in (("direct", direct), ("broader", wide)):
                    m = rx.search(c["text"]) if rx is not None else None
                    if m is None:
                        continue
                    quote = sentence_around(c["text"], m.start(), m.end())
                    if (c["set_id"], quote, via) not in seen:
                        seen.add((c["set_id"], quote, via))
                        found.append((klass, via, c, quote, m.group(0)))
                    break  # a direct match covers the broader one in the same chunk
        found.sort(key=lambda h: (h[1] != "direct", CLASS_ORDER.index(h[0])))
        return found

    def check(self, drug_key, drug_name, ref, allowed=None):
        """One flag for a drug and a condition, or None when the label says nothing."""
        found = self.hits(drug_key, ref, allowed)
        if not found:
            return None
        best = min(found, key=lambda h: (h[1] != "direct", CLASS_ORDER.index(h[0])))
        klass, via = best[0], best[1]
        top = [h for h in found if h[0] == klass and h[1] == via][:3]
        severity = CLASSES[klass][1]
        confidence = "MEDIUM" if klass != "MENTION" else "LOW"
        notes = []
        if via == "broader":
            confidence = "LOW"
            notes.append("Matched a broader MeSH term, not the condition named.")
        if ref.status == "past":
            confidence = lower(confidence)
            notes.append("The condition was reported as past.")
        if any(NEGATION.search(h[3]) for h in top):
            confidence = lower(confidence)
            notes.append("A quoted sentence contains a negation; read the quote in full.")
        evidence = [self._evidence(h[2], h[3]) for h in top]
        names = {"CONTRAINDICATED": "contraindications section", "BOXED": "boxed warning",
                 "WARNING": "warnings and precautions section",
                 "MENTION": "other sections"}  # fmt: skip
        why = f"The label's {names[klass]} names {top[0][4]!r} ({ref.name})."
        return Flag(
            type="BOXED_WARNING" if klass == "BOXED" else "DRUG_CONDITION",
            severity=severity, confidence=confidence, drugs=[drug_name], condition=ref.name,
            why_flagged=why, evidence=evidence, agreement=f"label_{klass.lower()}_{via}",
            suggested_action=ACTION.format(drug=drug_name, condition=ref.name), notes=notes,
        )  # fmt: skip

    def _evidence(self, chunk, quote):
        return Evidence(source="FDA_LABEL", set_id=chunk["set_id"], section=chunk["section"],
                        quote=quote, url=chunk["url"],
                        source_updated=date_text(chunk["effective_time"]),
                        retrieved_at=self.snap.get("openfda_label"))  # fmt: skip


def worst(flags):
    return max(flags, key=lambda f: SEVERITY_ORDER[f.severity]) if flags else None
