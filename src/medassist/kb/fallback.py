"""Guess ingredients for labels that have no openfda block, from their own text.

Low confidence by design: labels found this way are marked source='text_match' and should be
used only when an ingredient has no openfda-labelled label.
"""

import re
from collections import Counter

import duckdb

from medassist.kb.names import FORMS, METALS, SALTS, fold, normalize, set_key

MAX_NGRAM = 4
MAX_ACTIVES = 5  # more than this looks like a cosmetic or a kit, not a medicine
MIN_NAME_LEN = 4


def vocabulary(sets):
    """Single ingredient names known from openfda-labelled labels."""
    names = set()
    for key in sets.set_key:
        names.update(k for k in key.split(" + ") if len(k) >= MIN_NAME_LEN)
    # bare salt, metal and dosage-form words are not ingredients on their own
    return names - SALTS - METALS - FORMS


def find_names(text, vocab):
    """Longest-match scan of the text; returns a Counter of ingredient names."""
    tokens = fold(text).split()
    found, i = Counter(), 0
    while i < len(tokens):
        for n in range(min(MAX_NGRAM, len(tokens) - i), 0, -1):
            name = normalize(" ".join(tokens[i : i + n]))
            if name in vocab:
                found[name] += 1
                i += n
                break
        else:
            i += 1
    return found


def resolve_label(active_text, product_text, vocab):
    """Ingredient tuple for one label, or () if nothing convincing was found."""
    if active_text:
        head = re.split(r"\bpurposes?\b|\buses?\b", active_text, flags=re.I)[0]
        names = set(find_names(head, vocab))
    else:
        names = {n for n, c in find_names(product_text, vocab).items() if c >= 2}
    if not names or len(names) > MAX_ACTIVES:
        return ()
    return tuple(sorted(names))


def fallback_labels(db, vocab):
    con = duckdb.connect(str(db), read_only=True)
    rows = con.execute(
        """
        SELECT l.set_id, l.effective_time,
               max(CASE WHEN s.section = 'active_ingredient' THEN left(s.text, 400) END) AS active,
               max(CASE WHEN s.section = 'spl_product_data_elements' THEN left(s.text, 1500) END)
                   AS product
        FROM labels l JOIN label_sections s USING (set_id)
        WHERE NOT l.has_openfda AND s.section IN ('active_ingredient', 'spl_product_data_elements')
        GROUP BY l.set_id, l.effective_time
        """
    ).df()
    con.close()
    rows = rows.fillna("")
    out = []
    for r in rows.itertuples():
        ings = resolve_label(r.active, r.product, vocab)
        if ings:
            out.append((r.set_id, set_key(ings), r.effective_time, "", "text_match"))
    return out
