"""Metadata-filtered retrieval: BM25 and dense search fused with reciprocal rank fusion."""

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from medassist.index import bm25 as bm25_mod
from medassist.index import faiss_store
from medassist.index.build import load_bm25
from medassist.index.embed import bge_query, medcpt_query
from medassist.kb.names import set_key
from medassist.retrieval.rerank import rerank as rerank_hits

QUERY_ENCODERS = {"medcpt": medcpt_query, "bge": bge_query}


@dataclass
class Hit:
    chunk_id: str
    set_id: str
    set_key: str
    section: str
    heading: str
    text: str
    url: str
    effective_time: str
    source: str
    score: float = 0.0
    rerank_score: float | None = None


def rrf(rankings, constant=60):
    """Fuse ranked lists of row numbers: score = sum of 1 / (constant + rank), rank from 1."""
    fused = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            fused[row] = fused.get(row, 0.0) + 1.0 / (constant + rank)
    return sorted(fused, key=lambda r: (-fused[r], r)), fused


class Retriever:
    def __init__(self, folder, dense="medcpt", rrf_constant=60, candidates=50, rerank_top=10):
        self.folder = Path(folder)
        self.chunks = pd.read_parquet(self.folder / "chunks.parquet")
        self.bm25 = load_bm25(self.folder)
        self.dense_name = dense
        path = self.folder / f"{dense}.faiss"
        self.faiss = faiss.read_index(str(path)) if path.exists() else None
        self.rrf_constant, self.candidates, self.rerank_top = rrf_constant, candidates, rerank_top
        self._encoder = None
        self._by_set = self.chunks.groupby("set_key").indices
        self._section = self.chunks.section.to_numpy()
        self._also = self.chunks.also.to_numpy()
        self._vec = self.chunks.vec_id.to_numpy()
        self._rows_of_vec = pd.Series(np.arange(len(self.chunks))).groupby(self._vec).agg(list)

    def rows(self, ingredient_set=None, section_types=None):
        """Row numbers of the chunks that pass the metadata filters."""
        if ingredient_set is None:
            rows = np.arange(len(self.chunks))
        else:
            key = ingredient_set if isinstance(ingredient_set, str) else set_key(ingredient_set)
            rows = self._by_set.get(key, np.array([], dtype=int))
        if section_types:
            wanted = list(section_types)
            rows = rows[np.isin(self._section[rows], wanted) | np.isin(self._also[rows], wanted)]
        return rows

    def _query_vector(self, query):
        if self._encoder is None:
            self._encoder = QUERY_ENCODERS[self.dense_name]()
        return self._encoder.encode([query])[0]

    def _bm25_ranking(self, query, rows):
        s = bm25_mod.scores(self.bm25, query)[rows]
        order = np.argsort(-s, kind="stable")[: self.candidates]
        return [int(rows[i]) for i in order if s[i] > 0]

    def _dense_ranking(self, query, rows, everything):
        if self.faiss is None:
            raise RuntimeError(f"no {self.dense_name}.faiss in {self.folder}")
        allowed = None if everything else {int(self._vec[r]) for r in rows}
        found = faiss_store.search(self.faiss, self._query_vector(query), self.candidates, allowed)
        wanted = set(rows.tolist())
        ranking = []
        for vec_id, _ in found:
            ranking += [r for r in self._rows_of_vec[vec_id] if r in wanted]
        return ranking

    def retrieve(self, ingredient_set=None, section_types=None, query_terms="", k=10,
                 mode="hybrid", rerank=False):  # fmt: skip
        """Best chunks for the query terms, inside one ingredient set when given."""
        query = query_terms if isinstance(query_terms, str) else " ".join(query_terms)
        rows = self.rows(ingredient_set, section_types)
        if len(rows) == 0 or not query.strip():
            return []
        everything = len(rows) == len(self.chunks)
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(self._bm25_ranking(query, rows))
        if mode in ("dense", "hybrid"):
            rankings.append(self._dense_ranking(query, rows, everything))
        order, fused = rrf(rankings, self.rrf_constant)
        hits = [self._hit(r, fused[r]) for r in order[: max(k, self.rerank_top)]]
        if rerank:
            hits = rerank_hits(query, hits, self.rerank_top)
        return hits[:k]

    def _hit(self, row, score):
        c = self.chunks.iloc[row]
        return Hit(c.chunk_id, c.set_id, c.set_key, c.section, c.heading, c.text, c.url,
                   c.effective_time, c.source, score)  # fmt: skip
