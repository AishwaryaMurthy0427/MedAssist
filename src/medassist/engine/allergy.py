"""Allergy engine: the reported allergen against each drug's ingredients, classes and label text."""

import re

from medassist.engine.flags import SEVERITY_ORDER, Evidence, Flag
from medassist.engine.labels import date_text, phrase_regex, sentence_around
from medassist.index.sections import BOXED, CONTRA, WARN

HYPERSENSITIVITY = re.compile(
    r"hypersensitiv|allerg|anaphyla|angioedema|cross[\s-]?(?:sensitiv|reactiv)", re.I
)
SECTIONS = {CONTRA: ("SERIOUS", 0), BOXED: ("SERIOUS", 1), WARN: ("MODERATE", 2)}
ACTION = "Tell your pharmacist or prescriber about your {allergen} allergy before taking {drug}."


class AllergyEngine:
    def __init__(self, labels, terms, classes, snapshots=None):
        self.labels, self.terms, self.classes = labels, terms, classes
        self.snap = snapshots or {}

    def label_keys(self, key):
        if self.labels.has_label(key):
            return [key]
        return [p for p in key.split(" + ") if self.labels.has_label(p)]

    def epc(self, key):
        return {n for t, n in self.classes.classes_of(key) if t == "epc"}

    def names_regex(self, allergen_key, said):
        """Names of the allergen set, plus the person's own word when it is a plain word."""
        base = self.terms.names(allergen_key)
        word = (said or "").strip().lower()
        if len(word) < 5 or not word.isalpha() or (base is not None and base.search(word)):
            return base
        own = re.compile(phrase_regex(word), re.I)
        return own if base is None else re.compile(f"{base.pattern}|{own.pattern}", re.I)

    def label_hits(self, drug_key, allergen_key, said=None):
        """Hypersensitivity sentences in the drug's label that name the allergen or its class."""
        names = self.names_regex(allergen_key, said)
        classes = [rx for _, rx in self.terms.class_patterns(allergen_key)]
        found = []
        for lk in self.label_keys(drug_key):
            for c in self.labels.chunks(lk):
                if c["section"] not in SECTIONS:
                    continue
                for kind, rx in [("name", names)] + [("class", r) for r in classes]:
                    m = rx.search(c["text"]) if rx is not None else None
                    if m is None:
                        continue
                    quote = sentence_around(c["text"], m.start(), m.end(), reach=500)
                    if HYPERSENSITIVITY.search(quote):
                        found.append((kind, c, quote, m.group(0)))
        found.sort(key=lambda h: (h[0] != "name", SECTIONS[h[1]["section"]][1]))
        return found

    def check(self, drug_key, drug_name, allergen_key, allergen_name):
        same = sorted(set(drug_key.split(" + ")) & set(allergen_key.split(" + ")))
        hits = self.label_hits(drug_key, allergen_key, allergen_name)
        shared = sorted(self.epc(drug_key) & self.epc(allergen_key)) if not same else []
        if not (same or hits or shared):
            return None
        severity, confidence, notes, why = "UNKNOWN", "LOW", [], []
        evidence = []
        if same:
            severity, confidence = "SERIOUS", "HIGH"
            why.append(f"{drug_name} contains {', '.join(same)}, the ingredient you reported.")
        for kind, c, quote, _ in hits[:2]:
            evidence.append(self._evidence(c, quote))
            sev = SECTIONS[c["section"]][0]
            if SEVERITY_ORDER[sev] > SEVERITY_ORDER[severity]:
                severity = sev
            if kind == "name" and not same:
                confidence = "MEDIUM"
        if hits:
            kinds = {h[0] for h in hits}
            why.append("The label's hypersensitivity text names "
                       + ("the allergen." if "name" in kinds else "its drug class."))  # fmt: skip
        if hits and not same and {h[0] for h in hits} == {"class"}:
            confidence = "LOW"
        if shared:
            why.append("Both are in the same FDA class: " + ", ".join(shared) + ".")
            notes.append("Same-class listing is a prompt to ask, not a statement about "
                         "cross-reaction.")  # fmt: skip
        return Flag(type="ALLERGY", severity=severity, confidence=confidence, drugs=[drug_name],
                    condition=allergen_name, why_flagged=" ".join(why), evidence=evidence,
                    suggested_action=ACTION.format(allergen=allergen_name, drug=drug_name),
                    agreement="same_ingredient" if same else "label_text" if hits else "class",
                    notes=notes)  # fmt: skip

    def _evidence(self, chunk, quote):
        return Evidence(source="FDA_LABEL", set_id=chunk["set_id"], section=chunk["section"],
                        quote=quote, url=chunk["url"],
                        source_updated=date_text(chunk["effective_time"]),
                        retrieved_at=self.snap.get("openfda_label"))  # fmt: skip
