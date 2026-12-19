"""Write eval/gold_ddc.jsonl from raw label fields.

An item is a drug (one indexed label), a condition as a person would type it, and the class the
label text gives it:
  CONTRAINDICATED  the raw contraindications field names the condition
  BOXED            the raw boxed warning field names it (and contraindications does not)
  WARNING          a raw warnings or precautions field names it (and neither field above does)
  none             no raw field of the label that the engine reads names the condition

The condition is matched by a hand-written pattern per condition, not by MeSH terms, so the
gold set does not depend on the synonym lists it is used to measure. Items are written with
reviewed=false. The expected value comes from label text and says nothing about clinical truth.
"""

import json
import random
import re
from pathlib import Path

import duckdb
import pandas as pd

from medassist.engine.labels import newest_index, sentence_around
from medassist.index.sections import BOXED, CONTRA, FIELD_TYPES, WARN
from medassist.kb.conditions import ConditionIndex
from medassist.kb.ingredients import KB_DIR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "gold_ddc.jsonl"
SEED = 11
PER = {"CONTRAINDICATED": 2, "BOXED": 1, "WARNING": 2, "none": 3}

# what a person types -> pattern for label text
CONDITIONS = {
    "asthma": r"asthma",
    "stomach ulcer": r"\bulcer",
    "kidney disease": r"renal (?:impairment|failure|disease|insufficiency|dysfunction)"
                      r"|kidney (?:disease|failure|impairment|dysfunction)",
    "liver disease": r"hepatic (?:impairment|failure|disease|dysfunction)"
                     r"|liver (?:disease|failure|impairment|dysfunction)|cirrhosis",
    "heart failure": r"heart failure|cardiac failure",
    "hypertension": r"hypertension|high blood pressure",
    "diabetes": r"diabetes",
    "glaucoma": r"glaucoma",
    "epilepsy": r"epilep|seizure",
    "bleeding disorder": r"bleeding disorder|hemophilia|coagulopathy",
    "hypotension": r"hypotension|low blood pressure",
    "benign prostatic hyperplasia": r"prostatic (?:hyperplasia|hypertrophy)|enlarged prostate",
    "gout": r"\bgout",
    "hyperthyroidism": r"hyperthyroid|thyrotoxicosis",
    "parkinson disease": r"parkinson",
    "myasthenia gravis": r"myasthenia",
    "angina": r"\bangina",
    "stroke": r"\bstroke|cerebrovascular",
    "myocardial infarction": r"myocardial infarction|heart attack",
    "anemia": r"anemia",
    "hyperkalemia": r"hyperkalemia",
    "hypokalemia": r"hypokalemia",
    "pancreatitis": r"pancreatitis",
    "dementia": r"dementia",
    "migraine": r"migraine",
    "psychosis": r"psychosis|psychotic",
    "urinary retention": r"urinary retention",
    "colitis": r"colitis",
    "long qt syndrome": r"QT (?:interval )?prolong|long QT",
}  # fmt: skip
READ_FIELDS = {f: t for f, t in FIELD_TYPES.items() if t != "INDICATIONS"}


def raw_class(sections, rx):
    """(class, field, sentence) from the raw label fields, or ("none", None, None)."""
    found = {}
    for field, text in sections:
        kind = FIELD_TYPES.get(field)
        m = rx.search(text)
        if not m:
            continue
        if kind == CONTRA:
            found.setdefault("CONTRAINDICATED", (field, sentence_around(text, m.start(), m.end())))
        elif kind == BOXED:
            found.setdefault("BOXED", (field, sentence_around(text, m.start(), m.end())))
        elif kind == WARN:
            found.setdefault("WARNING", (field, sentence_around(text, m.start(), m.end())))
        elif field in READ_FIELDS:
            found.setdefault("MENTION", (field, sentence_around(text, m.start(), m.end())))
    for klass in ("CONTRAINDICATED", "BOXED", "WARNING", "MENTION"):
        if klass in found:
            return klass, *found[klass]
    return "none", None, None


def main():
    con = duckdb.connect(str(ROOT / "data/processed/medassist.duckdb"), read_only=True)
    ch = pd.read_parquet(newest_index(), columns=["set_key", "set_id"]).drop_duplicates()
    set_id = dict(zip(ch.set_key, ch.set_id, strict=True))
    scope = pd.read_csv(ROOT / "configs" / "scope_ingredients.csv").ingredient.str.lower()
    pool = [k for k in scope if k in set_id and " + " not in k][:200]
    raw = {k: con.execute("select section, text from label_sections where set_id = ?",
                          [set_id[k]]).fetchall() for k in pool}  # fmt: skip
    conditions = ConditionIndex.load(KB_DIR)
    rng = random.Random(SEED)
    items, dropped = [], []
    for text, pattern in CONDITIONS.items():
        r = conditions.resolve(text)
        if r["status"] != "resolved":
            dropped.append((text, r["status"]))
            continue
        rx = re.compile(pattern, re.I)
        by_class = {}
        for k in pool:
            klass, field, quote = raw_class(raw[k], rx)
            by_class.setdefault(klass, []).append((k, field, quote))
        for klass, n in PER.items():
            rows = by_class.get(klass, [])
            for k, field, quote in rng.sample(rows, min(n, len(rows))):
                items.append({"drug": k, "condition": text, "expected": klass,
                              "field": field, "quote": quote, "reviewed": False})  # fmt: skip
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for n, it in enumerate(items, 1):
            f.write(json.dumps({"id": f"ddc-{n:03d}", **it}, ensure_ascii=False) + "\n")
    counts = {k: sum(i["expected"] == k for i in items) for k in PER}
    print(len(items), counts, "dropped:", dropped)


if __name__ == "__main__":
    main()
