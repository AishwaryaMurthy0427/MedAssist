"""Run the seed queries through each retrieval variant and report hit@k, MRR and latency."""

import json
import statistics
import time

from medassist.eval.metrics import hit_at_k, percentile, reciprocal_rank
from medassist.index.sections import BOXED, CONTRA, WARN

SAFETY_SECTIONS = [BOXED, CONTRA, WARN]
KS = (1, 3, 5, 10)


def terms(q, ingredient_filter):
    """Without the ingredient filter the drug name has to be part of the query."""
    return q["query_terms"] if ingredient_filter else f"{q['ingredient_set']} {q['query_terms']}"


def run_variant(retriever, queries, mode, section_filter, ingredient_filter, rerank=False):
    """Metrics for one variant over all queries. Returns a dict."""
    ranks, times = [], []
    for q in queries:
        t = time.perf_counter()
        hits = retriever.retrieve(
            ingredient_set=q["ingredient_set"] if ingredient_filter else None,
            section_types=SAFETY_SECTIONS if section_filter else None,
            query_terms=terms(q, ingredient_filter), k=max(KS), mode=mode, rerank=rerank,
        )  # fmt: skip
        times.append(time.perf_counter() - t)
        ranks.append([h.chunk_id for h in hits])
    gold = [set(q["gold_chunk_ids"]) for q in queries]
    out = {f"hit@{k}": statistics.mean(hit_at_k(r, g, k) for r, g in zip(ranks, gold, strict=True))
           for k in KS}  # fmt: skip
    out["mrr"] = statistics.mean(reciprocal_rank(r, g) for r, g in zip(ranks, gold, strict=True))
    out["latency_median_s"] = statistics.median(times)
    out["latency_p95_s"] = percentile(times, 0.95)
    out["n"] = len(queries)
    return out


def by_kind(retriever, queries, **variant):
    result = {"all": run_variant(retriever, queries, **variant)}
    groups = {
        "literal": [q for q in queries if q["kind"] == "literal"],
        "paraphrase": [q for q in queries if q["kind"] == "paraphrase"],
        "paraphrase_no_shared_word": [q for q in queries if not q["shares_word"]],
    }
    for name, subset in groups.items():
        if subset:
            result[name] = run_variant(retriever, subset, **variant)
    return result


def dump(results, path):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
