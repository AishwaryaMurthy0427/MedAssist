"""Condition lexicon from MeSH descriptors, with synonyms and tree-based broader terms."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from medassist.kb.names import fold

ROOT = Path(__file__).resolve().parents[3]
SEED = ROOT / "configs" / "conditions_seed.csv"
KEEP_TREES = ("C", "F03")  # diseases, and mental disorders
FUZZY_ACCEPT = 95
FUZZY_SUGGEST = 85
MIN_FUZZY_LEN = 6


def parse_mesh(xml_path):
    """Read disease descriptors only. Streams the file so memory stays small."""
    rows = []
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag != "DescriptorRecord":
            continue
        trees = [t.text for t in el.findall("TreeNumberList/TreeNumber")]
        if any(t.startswith(KEEP_TREES) for t in trees):
            terms = {t.text for t in el.findall("ConceptList/Concept/TermList/Term/String")}
            rows.append(
                {
                    "ui": el.findtext("DescriptorUI"),
                    "name": el.findtext("DescriptorName/String"),
                    "tree_numbers": json.dumps(sorted(trees)),
                    "terms": json.dumps(sorted(terms)),
                }
            )
        el.clear()
    return pd.DataFrame(rows)


def load_seed(conditions, path=SEED):
    """Abbreviations -> MeSH preferred name. Returns (rows, seed lines with a missing MeSH name)."""
    seed = pd.read_csv(path)
    names = {n.lower() for n in conditions["name"]}
    ok = seed[seed.mesh_name.str.lower().isin(names)]
    return ok, seed[~seed.mesh_name.str.lower().isin(names)]


class ConditionIndex:
    def __init__(self, conditions, seed=None):
        self.c = conditions.set_index("ui")
        self.by_term = {}
        by_name = {n.lower(): ui for ui, n in self.c["name"].items()}
        for ui, row in self.c.iterrows():
            for term in [row["name"], *json.loads(row["terms"])]:
                self.by_term.setdefault(fold(term), set()).add(ui)
        self.abbreviations = set() if seed is None else {fold(a) for a in seed.abbreviation}
        if seed is not None:
            for r in seed.itertuples():
                self.by_term.setdefault(fold(r.abbreviation), set()).add(
                    by_name[r.mesh_name.lower()]
                )
        self.keys = sorted(self.by_term)
        self.tree_to_ui = {
            t: ui for ui, row in self.c.iterrows() for t in json.loads(row["tree_numbers"])
        }

    @classmethod
    def load(cls, folder, seed_path=SEED):
        conditions = pd.read_parquet(Path(folder) / "conditions.parquet")
        seed, _ = load_seed(conditions, seed_path)
        return cls(conditions, seed)

    def name(self, ui):
        return self.c.loc[ui, "name"]

    def resolve(self, text):
        """Return dict(status, uis, match, candidates). Unclear text is never guessed."""
        q = fold(text)
        found = self.by_term.get(q)
        if found is None and q.endswith("s"):
            found = self.by_term.get(q[:-1])
        if found:
            kind = "exact" if len(found) == 1 else "ambiguous"
            status = "resolved" if len(found) == 1 else "unresolved"
            return {"status": status, "uis": sorted(found), "match": kind, "candidates": []}
        if len(q) >= MIN_FUZZY_LEN:
            hits = process.extract(
                q, self.keys, scorer=fuzz.ratio, score_cutoff=FUZZY_SUGGEST, limit=5
            )
            uis = {ui for key, _, _ in hits for ui in self.by_term[key]}
            if hits and hits[0][1] >= FUZZY_ACCEPT and len(uis) == 1:
                return {
                    "status": "resolved",
                    "uis": sorted(uis),
                    "match": "fuzzy",
                    "candidates": [],
                }
            if hits:
                return {"status": "unresolved", "uis": [], "match": "fuzzy",
                        "candidates": sorted({self.name(u) for u in uis})}  # fmt: skip
        return {"status": "unresolved", "uis": [], "match": "unknown", "candidates": []}

    def exact(self, text):
        """Descriptor ids for an exact term (a plural is accepted); [] when there is none."""
        q = fold(text)
        found = self.by_term.get(q)
        if found is None and q.endswith("s"):
            found = self.by_term.get(q[:-1])
        return sorted(found) if found else []

    def synonyms(self, ui):
        return [self.c.loc[ui, "name"], *json.loads(self.c.loc[ui, "terms"])]

    def broader(self, ui, min_levels=1):
        """Ancestor descriptor names, nearest first, without repeats.

        min_levels drops the top of the tree: 3 keeps only ancestors at least three levels deep
        (so "Digestive System Diseases" is left out).
        """
        out = []
        for tree in json.loads(self.c.loc[ui, "tree_numbers"]):
            parts = tree.split(".")
            for end in range(len(parts) - 1, min_levels - 1, -1):
                parent = self.tree_to_ui.get(".".join(parts[:end]))
                if parent and self.name(parent) not in out:
                    out.append(self.name(parent))
        return out
