"""Drug-drug interaction engine: DDInter pairs, label cross-reference, merge, duplication.

No language model is involved. Every flag is built from a DDInter row or from a quote
cut out of stored label text.
"""

import itertools
from pathlib import Path

import duckdb
import pandas as pd

from medassist.engine.flags import SEVERITY_ORDER, Evidence, Flag, InteractionResult
from medassist.engine.labels import (
    BOXED,
    CONTRA,
    SECTION_ORDER,
    LabelText,
    Terms,
    date_text,
    sentence_around,
    snapshot_ids,
)
from medassist.kb.classes import ClassIndex
from medassist.kb.ingredients import KB_DIR
from medassist.kb.words import WordStats

# What each source says about severity. A label names another drug in a section; it does not
# grade the interaction, so the section decides: boxed warning and contraindication list the
# strongest statements, the interactions section is treated as moderate.
LABEL_SEVERITY = {BOXED: "SERIOUS", CONTRA: "SERIOUS", "DRUG_INTERACTIONS": "MODERATE"}
DDINTER_SEVERITY = {"Major": "SERIOUS", "Moderate": "MODERATE", "Minor": "MINOR",
                    "Unknown": "UNKNOWN"}  # fmt: skip
SECTION_WORDS = {BOXED: "boxed warning", CONTRA: "contraindications",
                 "DRUG_INTERACTIONS": "drug interactions"}  # fmt: skip
AGREEMENT = ("both", "ddinter_only", "label_only", "label_class_only", "ddinter_and_label_class")
MAX_QUOTES = 3
ACTION = "Discuss taking {a} and {b} together with your pharmacist or prescriber."
NOT_CHECKED = ["dose", "timing of doses", "interactions with food, alcohol or supplements"]


def key_of(drug):
    return drug if isinstance(drug, str) else drug.set_key


def worse(a, b):
    return a if SEVERITY_ORDER[a] >= SEVERITY_ORDER[b] else b


class DdiEngine:
    def __init__(self, pairs_path, labels, terms, classes, snapshots=None):
        self.labels, self.terms, self.classes = labels, terms, classes
        self.snap = snapshots or {}
        self.con = duckdb.connect(":memory:")
        self.con.execute(f"create view pairs as select * from read_parquet('{pairs_path}')")

    @classmethod
    def load(cls, folder=KB_DIR, index_chunks=None):
        folder = Path(folder)
        classes = ClassIndex.load(folder)
        terms = Terms(pd.read_parquet(folder / "aliases.parquet"), classes, WordStats.load(folder))
        pairs = (folder / "ddi_ingredient_pairs.parquet").as_posix()
        if not (folder / "ddi_ingredient_pairs.parquet").exists():
            raise FileNotFoundError(f"{pairs} is missing; run `make ddi`")
        return cls(pairs, LabelText.load(index_chunks), terms, classes, snapshot_ids())

    # DDInter -------------------------------------------------------------------------------
    def ddinter(self, key_a, key_b):
        """Best DDInter row over all ingredient cross-pairs: (level, drug_a, drug_b) or None."""
        a, b = key_a.split(" + "), key_b.split(" + ")
        cross = [tuple(sorted(p)) for p in itertools.product(a, b) if p[0] != p[1]]
        if not cross:
            return None
        rows = self.con.execute(
            "select p.level, p.drug_a, p.drug_b, p.id_a, p.id_b from pairs p "
            "join (select unnest(?) as x, unnest(?) as y) q on p.ing_a = q.x and p.ing_b = q.y",
            [[x for x, _ in cross], [y for _, y in cross]],
        ).fetchall()
        rank = {"Unknown": 0, "Minor": 1, "Moderate": 2, "Major": 3}
        return max(rows, key=lambda r: rank[r[0]]) if rows else None

    # Labels --------------------------------------------------------------------------------
    def label_keys(self, key):
        """Index keys holding the label text for this drug: the set itself or its ingredients."""
        if self.labels.has_label(key):
            return [key]
        return [p for p in key.split(" + ") if self.labels.has_label(p)]

    def mentions(self, owner, other):
        """Quotes from the owner's label that name the other drug or its FDA class.

        Returns (name_quotes, class_quotes); each item is (Evidence, section, matched text).
        """
        pattern = self.terms.names(other)
        classes = self.terms.class_patterns(other)
        names, by_class = [], []
        for ok in self.label_keys(owner):
            for c in sorted(self.labels.chunks(ok), key=lambda c: SECTION_ORDER[c["section"]]):
                text = c["text"]
                for rx, out in [(pattern, names)] + [(r, by_class) for _, r in classes]:
                    m = rx.search(text) if rx is not None else None
                    if m is None:
                        continue
                    quote = sentence_around(text, m.start(), m.end())
                    out.append((self._evidence(c, quote), c["section"], m.group(0)))
        return dedupe(names), dedupe(by_class)

    def _evidence(self, chunk, quote):
        return Evidence(source="FDA_LABEL", set_id=chunk["set_id"], section=chunk["section"],
                        quote=quote, url=chunk["url"],
                        source_updated=date_text(chunk["effective_time"]),
                        retrieved_at=self.snap.get("openfda_label"))  # fmt: skip

    # One pair ------------------------------------------------------------------------------
    def check_pair(self, drug_a, drug_b, names=None):
        """The flag for one pair of drugs, or None when no source reports anything."""
        ka, kb = key_of(drug_a), key_of(drug_b)
        na, nb = names or (ka, kb)
        if set(ka.split(" + ")) & set(kb.split(" + ")) and set(ka.split(" + ")) == set(
            kb.split(" + ")
        ):
            return None
        row = self.ddinter(ka, kb)
        a_names, a_class = self.mentions(ka, kb)
        b_names, b_class = self.mentions(kb, ka)
        name_hits, class_hits = a_names + b_names, a_class + b_class
        if not (row or name_hits or class_hits):
            return None
        return self._merge(na, nb, row, name_hits, class_hits, ka, kb)

    def _merge(self, na, nb, row, name_hits, class_hits, ka, kb):
        evidence, severity, notes, why = [], "UNKNOWN", [], []
        level = row[0] if row else None
        if row:
            severity = worse(severity, DDINTER_SEVERITY[level])
            evidence.append(Evidence(
                source="DDINTER",
                record=f"DDInter 2.0 lists {row[1]} with {row[2]} as {level}",
                url="https://ddinter2.scbdd.com/", source_updated="2024-05-14",
                retrieved_at=self.snap.get("ddinter"),
            ))  # fmt: skip
            why.append(f"DDInter lists the pair as {level}.")
        hits = name_hits or class_hits
        for ev, section, _ in hits[:MAX_QUOTES]:
            evidence.append(ev)
            severity = worse(severity, LABEL_SEVERITY[section])
        if name_hits:
            sections = sorted({s for _, s, _ in name_hits}, key=SECTION_ORDER.get)
            why.append("A label names the other drug in: "
                       + ", ".join(SECTION_WORDS[s] for s in sections) + ".")  # fmt: skip
        elif class_hits:
            terms = sorted({m.lower() for _, _, m in class_hits})
            why.append("A label mentions a class of the other drug (" + ", ".join(terms[:3])
                       + ") but not the drug itself.")  # fmt: skip
        if row and name_hits:
            agreement, confidence = "both", "HIGH"
        elif row and class_hits:
            agreement, confidence = "ddinter_and_label_class", "MEDIUM"
        elif row:
            agreement, confidence = "ddinter_only", "MEDIUM"
            owners = [k for k in (ka, kb) if not self.label_keys(k)]
            if owners:
                notes.append("No indexed label text for " + ", ".join(owners)
                             + ", so only DDInter was available.")  # fmt: skip
            else:
                notes.append(f"DDInter lists this pair as {level}; the sections searched in both "
                             "labels (boxed warning, contraindications, drug interactions) do "
                             "not name the other drug or its FDA class.")  # fmt: skip
        elif name_hits:
            agreement, confidence = "label_only", "MEDIUM"
            notes.append("DDInter has no record for this pair.")
        else:
            agreement, confidence = "label_class_only", "LOW"
            notes.append("DDInter has no record for this pair.")
        return Flag(type="DRUG_DRUG", severity=severity, confidence=confidence, drugs=[na, nb],
                    why_flagged=" ".join(why), evidence=evidence,
                    suggested_action=ACTION.format(a=na, b=nb), agreement=agreement,
                    ddinter_level=level, notes=notes)  # fmt: skip

    # Lists ---------------------------------------------------------------------------------
    def check_list(self, drugs, pairs=None):
        """All pairs in the list, or only the given index pairs, plus duplication flags."""
        keys = [key_of(d) for d in drugs]
        names = [d if isinstance(d, str) else (d.input or d.set_key) for d in drugs]
        flags = []
        index_pairs = pairs if pairs is not None else itertools.combinations(range(len(keys)), 2)
        for i, j in index_pairs:
            flag = self.check_pair(keys[i], keys[j], (names[i], names[j]))
            if flag:
                flags.append(flag)
            flags += self.duplication(keys[i], keys[j], names[i], names[j])
        flags.sort(key=lambda f: (-SEVERITY_ORDER[f.severity], f.confidence != "HIGH"))
        for n, f in enumerate(flags, 1):
            f.id = f"F{n}"
        no_label = [n for n, k in zip(names, keys, strict=True) if not self.label_keys(k)]
        not_checked = list(NOT_CHECKED)
        no_class = [n for n, k in zip(names, keys, strict=True) if not self.classes.classes_of(k)]
        if no_class:
            not_checked.append("interactions named only by drug class, for " + ", ".join(no_class)
                               + " (the label data lists no FDA class for them)")  # fmt: skip
        return InteractionResult(
            flags=flags,
            checked=[
                "drug-drug (DDInter)",
                "drug-drug (label boxed warning, contraindications, drug interactions)",
                "duplication (same ingredient or FDA class)",
            ],  # fmt: skip
            not_checked=not_checked,
            no_label=no_label,
            no_class=no_class,
        )

    def duplication(self, ka, kb, na, nb):
        """Same ingredient in both, or the same FDA established class (EPC) on different ones."""
        same = sorted(set(ka.split(" + ")) & set(kb.split(" + ")))
        if same:
            return [Flag(type="DUPLICATION", severity="UNKNOWN", confidence="MEDIUM",
                         drugs=[na, nb],
                         why_flagged="Both contain " + ", ".join(same) + ".",
                         suggested_action=ACTION.format(a=na, b=nb), agreement="ingredient",
                         notes=["The sources do not grade duplication."])]  # fmt: skip
        epc_a = {n for t, n in self.classes.classes_of(ka) if t == "epc"}
        shared = sorted(epc_a & {n for t, n in self.classes.classes_of(kb) if t == "epc"})
        if not shared:
            return []
        return [Flag(type="DUPLICATION", severity="UNKNOWN", confidence="LOW", drugs=[na, nb],
                     why_flagged="Same FDA class: " + ", ".join(shared) + ".",
                     suggested_action=ACTION.format(a=na, b=nb), agreement="class",
                     notes=["Same-class listing is a prompt to ask, not a statement that the "
                            "combination is a problem."])]  # fmt: skip


def dedupe(items):
    seen, out = set(), []
    for ev, section, matched in items:
        if (ev.set_id, ev.quote) in seen:
            continue
        seen.add((ev.set_id, ev.quote))
        out.append((ev, section, matched))
    return sorted(out, key=lambda t: SECTION_ORDER[t[1]])
