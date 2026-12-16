"""Write eval/gold_retrieval_seed.jsonl from the current index."""

import sys
from pathlib import Path

import pandas as pd

from medassist.eval import seed
from medassist.kb.conditions import ConditionIndex

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = [
    "Hypertension", "Asthma", "Glaucoma", "Epilepsy", "Heart Failure", "Peptic Ulcer",
    "Diabetes Mellitus", "Hypothyroidism", "Hyperthyroidism", "Angina Pectoris",
    "Gastrointestinal Hemorrhage", "Kidney Diseases", "Liver Diseases", "Depression",
    "Prostatic Hyperplasia", "Myasthenia Gravis", "Psoriasis",
    "Glucosephosphate Dehydrogenase Deficiency",
]  # fmt: skip


def main(version):
    folder = ROOT / "data" / "index" / version
    chunks = pd.read_parquet(
        folder / "chunks.parquet", columns=["chunk_id", "set_key", "section", "text"]
    )
    idx = ConditionIndex.load(ROOT / "data" / "processed" / "kb")
    wanted = []
    for name in CONDITIONS:
        ui = next((u for u, n in idx.c["name"].items() if n.lower() == name.lower()), None)
        if ui is None:
            print("not in MeSH:", name)
            continue
        wanted.append((name, idx.synonyms(ui)))
    queries = seed.build_queries(chunks, wanted, version)
    seed.write(queries, ROOT / "eval" / "gold_retrieval_seed.jsonl")
    kinds = pd.Series([q["kind"] for q in queries]).value_counts().to_dict()
    print(len(queries), kinds, "conditions:", len({q["condition"] for q in queries}))


if __name__ == "__main__":
    main(sys.argv[1])
