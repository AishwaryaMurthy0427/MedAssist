"""Cut section text into chunks. Chunk text is always an exact slice of the section text."""

import hashlib
import re

import pandas as pd

from medassist.index.sections import (
    ALSO,
    FIELD_TYPES,
    OTHER,
    SPLIT_BY_HEADING,
    heading_type,
    split_subsections,
)

DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid="


def windows(text, start, end, max_chars, overlap):
    """Spans of at most max_chars inside [start, end), cut at sentence ends when possible."""
    pos = start
    while pos < end:
        stop = min(pos + max_chars, end)
        if stop < end:
            cut = text.rfind(". ", pos + max_chars // 2, stop)
            if cut != -1:
                stop = cut + 1
        yield pos, stop
        if stop >= end:
            return
        nxt = stop - overlap
        space = text.find(" ", nxt, stop)
        pos = space + 1 if space != -1 else stop


def clean_span(text, start, stop):
    chunk = text[start:stop]
    lead = len(chunk) - len(chunk.lstrip())
    return start + lead, start + lead + len(chunk.strip())


def text_hash(text):
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def chunk_section(text, field, max_chars, overlap):
    """Yield (section, also, heading, start, end) for one field's text."""
    base = FIELD_TYPES[field]
    for head, s, e in split_subsections(text):
        kind = heading_type(head) if field in SPLIT_BY_HEADING and head else base
        for a, b in windows(text, s, e, max_chars, overlap):
            a, b = clean_span(text, a, b)
            if b > a:
                yield kind or OTHER, ALSO.get(field, ""), head, a, b


def chunk_frame(sections, max_chars, overlap, min_chars=0):
    """One row per chunk, sorted by chunk_id so vec_id does not depend on input order."""
    rows = []
    for r in sections.itertuples(index=False):
        for n, (kind, also, head, a, b) in enumerate(
            chunk_section(r.text, r.field, max_chars, overlap)
        ):
            body = r.text[a:b]
            if len(body) < min_chars:
                continue
            rows.append(
                (
                    f"{r.set_id}:{r.field}:{n}", r.set_id, r.set_key, r.source, r.effective_time,
                    r.field, kind, also, head, a, b, body, text_hash(body),
                )
            )  # fmt: skip
    cols = ["chunk_id", "set_id", "set_key", "source", "effective_time", "field", "section",
            "also", "heading", "start", "end", "text", "text_hash"]  # fmt: skip
    df = pd.DataFrame(rows, columns=cols).sort_values("chunk_id").reset_index(drop=True)
    df["url"] = DAILYMED + df.set_id
    df["shared_by_n_labels"] = df.groupby("text_hash").set_id.transform("nunique")
    codes, _ = pd.factorize(df.text_hash)
    df["vec_id"] = codes
    return df
