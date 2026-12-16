"""Seed retrieval queries. Gold chunks are found by searching the label text for the condition."""

import json
import random
import re

SAFETY = ["BOXED_WARNING", "CONTRAINDICATIONS", "WARNINGS_PRECAUTIONS"]
MIN_TERM = 5


def usable_terms(synonyms):
    """Plain entry terms: no inverted 'Failure, Renal' forms, not too short."""
    seen, out = set(), []
    for t in synonyms:
        t = t.strip()
        if "," in t or len(t) < MIN_TERM or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
    return out


def term_regex(term):
    return re.compile(r"\b" + re.escape(term.lower()) + r"\b")


def find_gold(chunks, terms):
    """Per set_key: safety-section chunks that contain any of the terms, with the terms found."""
    safe = chunks[chunks.section.isin(SAFETY)]
    low = safe.text.str.lower()
    found = {}
    for t in terms:
        mask = low.str.contains(term_regex(t).pattern, regex=True)
        for row in safe[mask].itertuples():
            found.setdefault(row.set_key, {}).setdefault(row.chunk_id, set()).add(t)
    return found


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4}


def build_queries(chunks, conditions, index_version, n=40, per_condition=4, seed=7):
    """conditions: list of (mesh name, synonyms). Half literal, half paraphrase."""
    single = set(chunks[~chunks.set_key.str.contains(" + ", regex=False)].set_key)
    rng = random.Random(seed)
    text_of = chunks.set_index("chunk_id").text
    literal, para = [], []
    for name, synonyms in conditions:
        terms = usable_terms(synonyms)
        found = {k: v for k, v in find_gold(chunks, terms).items() if k in single}
        keys = sorted(found)
        rng.shuffle(keys)
        n_lit = n_par = 0
        for key in keys:
            gold = found[key]
            in_text = set().union(*gold.values())
            gold_words = set().union(*(words(text_of[c]) for c in gold))
            unseen = [t for t in terms if t not in in_text]
            unseen.sort(key=lambda t: bool(words(t) & gold_words))
            base = {"ingredient_set": key, "condition": name,
                    "gold_chunk_ids": sorted(gold),
                    "gold_sections": sorted({chunks.set_index("chunk_id").section[c]
                                             for c in gold}),
                    "needs_review": True, "index_version": index_version}  # fmt: skip
            if n_lit < per_condition // 2:
                term = sorted(in_text)[0]
                literal.append({**base, "kind": "literal", "query_terms": term,
                                "shares_word": True,
                                "question": f"Does {key} warn about {term}?"})  # fmt: skip
                n_lit += 1
            elif n_par < per_condition // 2 and unseen:
                term = unseen[0]
                para.append({**base, "kind": "paraphrase", "query_terms": term,
                             "shares_word": bool(words(term) & gold_words),
                             "question": f"Does {key} warn about {term}?"})  # fmt: skip
                n_par += 1
    half = n // 2
    picked = rng.sample(literal, min(half, len(literal))) + rng.sample(para, min(half, len(para)))
    for i, q in enumerate(picked, start=1):
        q["id"] = f"q{i:02d}"
    return picked


def write(queries, path):
    with open(path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q) + "\n")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
