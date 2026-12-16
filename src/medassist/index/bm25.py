"""BM25 over chunk text with the bm25s library."""

import bm25s
import numpy as np
import Stemmer

STEM = Stemmer.Stemmer("english")


def tokens(texts):
    return bm25s.tokenize(
        texts, stopwords="en", stemmer=STEM, return_ids=False, show_progress=False
    )


def build(texts):
    index = bm25s.BM25()
    index.index(bm25s.tokenize(texts, stopwords="en", stemmer=STEM, show_progress=False),
                show_progress=False)  # fmt: skip
    return index


def scores(index, query):
    """BM25 score of every chunk for one query string."""
    q = tokens([query])[0]
    q = [t for t in q if t in index.vocab_dict]
    if not q:
        return np.zeros(index.scores["num_docs"], dtype=np.float32)
    return index.get_scores(q)
