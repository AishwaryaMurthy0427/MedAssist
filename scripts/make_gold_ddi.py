"""Write eval/gold_ddi.jsonl from raw label text, not from DDInter.

Three kinds of item:
  flag        one label names the other drug in its boxed warning, contraindications or drug
              interactions field (the quote is recorded, cut from the raw field, not a chunk)
  class_only  one label names a drug class in those fields, the other drug belongs to that class
              by its FDA class listing, and neither label names the other drug
  no_flag     DDInter has no record, neither whole label names the other drug, the two drugs
              share no FDA class, and neither label names the other's class in those fields

Every item is written with reviewed=false. Expected values come from label text; the person
reviewing them should check the quotes, not trust this file.
"""

import json
import random
import re
from pathlib import Path

import duckdb
import pandas as pd

from medassist.engine.ddi import DdiEngine
from medassist.engine.labels import newest_index, sentence_around

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "gold_ddi.jsonl"
FIELDS = ("boxed_warning", "contraindications", "drug_interactions")

# Pairs to try. A pair is written only if the raw text confirms it.
FLAG_CANDIDATES = [
    "warfarin|ibuprofen", "warfarin|naproxen", "warfarin|aspirin", "warfarin|fluconazole",
    "warfarin|amiodarone", "simvastatin|clarithromycin", "simvastatin|itraconazole",
    "simvastatin|ketoconazole", "sertraline|phenelzine", "fluoxetine|phenelzine",
    "tramadol|fluoxetine", "lisinopril|spironolactone", "digoxin|amiodarone",
    "methotrexate|trimethoprim", "clopidogrel|omeprazole", "oxycodone|alprazolam",
    "atorvastatin|clarithromycin", "ciprofloxacin|tizanidine", "potassium chloride|spironolactone",
    "amlodipine|simvastatin", "sildenafil|ritonavir", "citalopram|linezolid",
    "lorazepam|oxycodone", "clonazepam|morphine", "escitalopram|tramadol", "ibuprofen|methotrexate",
    "rivaroxaban|ketoconazole", "apixaban|ketoconazole", "colchicine|clarithromycin",
    "tramadol|sertraline", "nitroglycerin|sildenafil", "nitroglycerin|tadalafil",
    "isosorbide mononitrate|sildenafil", "lithium|ibuprofen",
]  # fmt: skip

# keyword in the label text -> pattern for the FDA class names of the member drugs
CLASS_KEYWORDS = {
    "NSAIDs": (r"\bNSAIDs?\b", r"nonsteroidal"),
    "ACE inhibitors": (r"\bACE[\s-]inhibitors?\b", r"angiotensin converting enzyme"),
    "SSRIs": (r"\bSSRIs?\b", r"serotonin (re)?uptake inhibitor"),
    "MAOIs": (r"\bMAOIs?\b", r"monoamine oxidase inhibitor"),
    "benzodiazepines": (r"\bbenzodiazepines?\b", r"benzodiazepine"),
    "opioids": (r"\bopioids?\b", r"opioid (agonist|analgesic)"),
    "CYP3A4 inhibitors": (r"CYP3A4 inhibitors", r"cytochrome p450 3a4 inhibitors"),
    "diuretics": (r"\bdiuretics\b", r"diuretic"),
    "anticoagulants": (r"\banticoagulants?\b", r"anticoagulant"),
    "statins": (r"\bstatins?\b", r"hmg-coa reductase"),
    "macrolides": (r"\bmacrolides?\b", r"macrolide"),
    "nitrates": (r"\bnitrates?\b", r"nitrate"),
}
PER_KEYWORD = 3
NEGATED = re.compile(
    r"without|no (clinically )?significant|not (been )?(found|observed)|false-positive|safely",
    re.I,
)
NO_FLAG_TARGET = 26
SEED = 7


class Raw:
    def __init__(self):
        self.engine = DdiEngine.load()
        self.con = duckdb.connect(str(ROOT / "data/processed/medassist.duckdb"), read_only=True)
        ch = pd.read_parquet(newest_index(), columns=["set_key", "set_id"]).drop_duplicates()
        self.set_id = dict(zip(ch.set_key, ch.set_id, strict=True))
        self.cache = {}
        self.pairs = self.engine.con.execute("select ing_a, ing_b from pairs").df()
        self.known_pairs = set(zip(self.pairs.ing_a, self.pairs.ing_b, strict=True))

    def sections(self, key):
        if key not in self.cache:
            rows = self.con.execute(
                "select section, text from label_sections where set_id = ?", [self.set_id[key]]
            ).fetchall()
            self.cache[key] = rows
        return self.cache[key]

    def names(self, owner, other, fields=FIELDS):
        """First (section, sentence) in the owner's raw label naming the other drug."""
        rx = self.engine.terms.names(other)
        for section, text in self.sections(owner):
            if rx is not None and (fields is None or section in fields):
                m = rx.search(text)
                if m:
                    return section, sentence_around(text, m.start(), m.end())
        return None

    def keyword(self, owner, pattern):
        rx = re.compile(pattern, re.I)
        for section, text in self.sections(owner):
            if section in FIELDS:
                m = rx.search(text)
                if m:
                    return section, sentence_around(text, m.start(), m.end())
        return None

    def classes(self, key):
        return [n for _, n in self.engine.classes.classes_of(key)]

    def ddinter(self, a, b):
        return tuple(sorted((a, b))) in self.known_pairs


def item(n, kind, a, b, **extra):
    return {"id": f"ddi-{n:03d}", "expected": kind, "a": a, "b": b, **extra, "reviewed": False}


def flag_items(raw):
    out, dropped = [], []
    for pair in FLAG_CANDIDATES:
        a, b = pair.split("|")
        if a not in raw.set_id or b not in raw.set_id:
            dropped.append((pair, "no indexed label"))
            continue
        found = raw.names(a, b) or raw.names(b, a)
        owner = a if raw.names(a, b) else b
        if not found:
            dropped.append((pair, "no mention in the three fields"))
            continue
        out.append(("flag", a, b, {"label_of": owner, "section": found[0], "quote": found[1]}))
    return out, dropped


def class_items(raw, keys):
    out = []
    for word, (text_rx, class_rx) in CLASS_KEYWORDS.items():
        members = [k for k in keys if any(re.search(class_rx, c, re.I) for c in raw.classes(k))]
        owners = [k for k in keys if raw.keyword(k, text_rx)]
        taken = 0
        for a in owners:
            for b in members:
                if taken >= PER_KEYWORD:
                    break
                if a == b or raw.names(a, b) or raw.names(b, a):
                    continue
                if any(re.search(class_rx, c, re.I) for c in raw.classes(a)):
                    continue  # a label describing its own class is not an interaction statement
                if NEGATED.search(raw.keyword(a, text_rx)[1]):
                    continue
                if any(a == x[1] and b == x[2] for x in out):
                    continue
                section, quote = raw.keyword(a, text_rx)
                out.append(
                    (
                        "class_only",
                        a,
                        b,
                        {
                            "label_of": a,
                            "keyword": word,
                            "section": section,
                            "quote": quote,
                            "class_of_b": [
                                c for c in raw.classes(b) if re.search(class_rx, c, re.I)
                            ],
                        },
                    )
                )
                taken += 1
                break
    return out


def no_flag_items(raw, keys):
    rng = random.Random(SEED)
    out, tried = [], set()
    while len(out) < NO_FLAG_TARGET and len(tried) < 20000:
        a, b = rng.sample(keys, 2)
        if (a, b) in tried or (b, a) in tried:
            continue
        tried.add((a, b))
        if raw.ddinter(a, b) or raw.names(a, b, None) or raw.names(b, a, None):
            continue
        if set(raw.classes(a)) & set(raw.classes(b)):
            continue
        if _class_named(raw, a, b) or _class_named(raw, b, a):
            continue
        out.append(("no_flag", a, b, {}))
    return out


def _class_named(raw, owner, other):
    for _, rx in raw.engine.terms.class_patterns(other):
        for section, text in raw.sections(owner):
            if section in FIELDS and rx.search(text):
                return True
    return False


def main():
    raw = Raw()
    scope = pd.read_csv(ROOT / "configs" / "scope_ingredients.csv").ingredient.str.lower()
    keys = [k for k in scope if k in raw.set_id and " + " not in k][:200]
    flags, dropped = flag_items(raw)
    items = flags + class_items(raw, keys) + no_flag_items(raw, keys)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for n, (kind, a, b, extra) in enumerate(items, 1):
            f.write(json.dumps(item(n, kind, a, b, **extra), ensure_ascii=False) + "\n")
    counts = {k: sum(1 for i in items if i[0] == k) for k in ("flag", "class_only", "no_flag")}
    print(counts, "dropped:", dropped)


if __name__ == "__main__":
    main()
