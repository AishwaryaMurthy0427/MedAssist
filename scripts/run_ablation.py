"""Run the retrieval ablation on the seed queries and write the tables into docs/results.md."""

import json
import sys
from pathlib import Path

from medassist.eval import seed
from medassist.eval.run_eval import by_kind
from medassist.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- retrieval:start -->", "<!-- retrieval:end -->"

# (label, dense model, mode, rerank, section filter, ingredient filter)
VARIANTS = [
    ("BM25", "medcpt", "bm25", False, True, True),
    ("MedCPT dense", "medcpt", "dense", False, True, True),
    ("Hybrid (BM25 + MedCPT, RRF)", "medcpt", "hybrid", False, True, True),
    ("Hybrid + rerank of the top 10", "medcpt", "hybrid", True, True, True),
    ("Hybrid + rerank of the top 5", "medcpt", "hybrid", True, True, True),
    ("BM25, no section filter", "medcpt", "bm25", False, False, True),
    ("MedCPT dense, no section filter", "medcpt", "dense", False, False, True),
    ("Hybrid, no section filter", "medcpt", "hybrid", False, False, True),
    ("Hybrid + rerank of the top 10, no section filter", "medcpt", "hybrid", True, False, True),
    ("bge-small dense", "bge", "dense", False, True, True),
    ("Hybrid (BM25 + bge-small)", "bge", "hybrid", False, True, True),
    ("BM25, whole corpus", "medcpt", "bm25", False, True, False),
    ("Hybrid, whole corpus", "medcpt", "hybrid", False, True, False),
    ("Hybrid, whole corpus, no section filter", "medcpt", "hybrid", False, False, False),
]  # fmt: skip


RERANK_TOP = {"Hybrid + rerank of the top 5": 5}


def table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def render(results, meta, n_queries):
    f = lambda x: f"{x:.3f}"  # noqa: E731
    main = [(label, *[f(r["all"][m]) for m in ("hit@1", "hit@5", "hit@10", "mrr")],
             f"{r['all']['latency_median_s']:.3f}", f"{r['all']['latency_p95_s']:.3f}")
            for label, r in results.items()]  # fmt: skip
    groups = ["literal", "paraphrase", "paraphrase_no_shared_word"]
    split = [(label, *[f(r[g]["hit@5"]) + " / " + f(r[g]["mrr"]) for g in groups])
             for label, r in results.items()]  # fmt: skip
    return "\n".join([
        START,
        f"## Phase 3: retrieval ablation\n\nIndex {meta['version']}: {meta['chunks']:,} chunks "
        f"({meta['distinct_texts']:,} distinct texts) from {meta['labels']:,} labels, "
        f"{n_queries} seed queries (needs_review: true). Hardware: 4 physical cores, 7.8 GB RAM, "
        "no GPU used. Latency is per query with the models already loaded, including "
        "the query encoder and the rerank when it is on.\n",
        "### Seed queries, safety sections of the named drug unless stated\n",
        table(main, ["variant", "hit@1", "hit@5", "hit@10", "MRR", "median s", "p95 s"]),
        "\n### By query kind (hit@5 / MRR)\n",
        table(split, ["variant", "literal", "paraphrase", "paraphrase, no shared word"]),
        END,
    ])  # fmt: skip


def write_results(block):
    path = ROOT / "docs" / "results.md"
    text = path.read_text(encoding="utf-8")
    if START in text:
        head, rest = text.split(START, 1)
        tail = rest.split(END, 1)[1]
        text = head + block + tail
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def main(version):
    folder = ROOT / "data" / "index" / version
    queries = seed.read(ROOT / "eval" / "gold_retrieval_seed.jsonl")
    meta = json.loads((folder / "meta.json").read_text())
    retrievers = {m: Retriever(folder, dense=m) for m in ("medcpt", "bge")}
    for r in retrievers.values():
        r.retrieve("warfarin", None, "bleeding", k=3, mode="dense", rerank=True)  # warm up
    results = {}
    for label, model, mode, rerank, sec, ing in VARIANTS:
        retrievers[model].rerank_top = RERANK_TOP.get(label, 10)
        results[label] = by_kind(
            retrievers[model], queries, mode=mode, section_filter=sec,
            ingredient_filter=ing, rerank=rerank,
        )  # fmt: skip
        print(label, results[label]["all"])
    (folder / "ablation.json").write_text(json.dumps(results, indent=2))
    write_results(render(results, meta, len(queries)))


if __name__ == "__main__":
    main(sys.argv[1])
