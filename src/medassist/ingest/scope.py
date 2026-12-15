import re
from collections import Counter

import pandas as pd
import requests

EVENT_URL = "https://api.fda.gov/drug/event.json"
FIELD = "patient.drug.openfda.generic_name.exact"


def event_counts(limit=500):
    """FAERS report counts per generic-name string. 500 is the largest limit without a key."""
    r = requests.get(EVENT_URL, params={"count": FIELD, "limit": limit}, timeout=60)
    r.raise_for_status()
    return r.json()["results"]


STRENGTH = re.compile(r"\s+\d[\d.,/]*\s*(mg|mcg|g|ml|%|iu|unit\w*|meq)(?![a-z]).*$")


def clean_name(name):
    """Lower-case, collapse spaces and drop a trailing strength such as '81 mg'."""
    return STRENGTH.sub("", re.sub(r"\s+", " ", name.lower().strip()))


def rank_ingredients(counts):
    """Split combination names into single ingredients and add up their report counts."""
    totals = Counter()
    for row in counts:
        for part in row["term"].split(","):
            part = clean_name(part)
            if part:
                totals[part] += row["count"]
    return totals


def ddinter_names(ddi):
    return set(ddi.drug_a.map(clean_name)) | set(ddi.drug_b.map(clean_name))


def build_scope(totals, ddi, top_n):
    """Top-N ingredients plus every DDInter partner of those that DDInter names."""
    top = [name for name, _ in totals.most_common(top_n)]
    top_set = set(top)
    a = ddi.drug_a.map(clean_name)
    b = ddi.drug_b.map(clean_name)
    partners = set(b[a.isin(top_set)]) | set(a[b.isin(top_set)])
    extra = sorted(partners - top_set)
    return top, extra


def to_frame(top, extra, totals):
    rows = [(n, totals.get(n, 0), "top_n") for n in top]
    rows += [(n, totals.get(n, 0), "ddinter_partner") for n in extra]
    return pd.DataFrame(rows, columns=["ingredient", "report_count", "reason"])
