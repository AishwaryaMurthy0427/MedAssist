"""Flat inner-product FAISS index over the distinct chunk vectors."""

import faiss
import numpy as np


def build(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def search(index, query, k, allowed=None):
    """Top k (vec_id, score). allowed limits the search to those vec_ids."""
    params = None
    if allowed is not None:
        if len(allowed) == 0:
            return []
        params = faiss.SearchParameters()
        params.sel = faiss.IDSelectorBatch(np.asarray(sorted(allowed), dtype=np.int64))
    scores, ids = index.search(np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1), k,
                               params=params)  # fmt: skip
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]
