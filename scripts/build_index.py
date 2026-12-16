"""Build the retrieval index. Run after make ingest and make kb.

Stage 1 (always): pick labels, cut chunks, build BM25, write the texts to embed.
Stage 2 (when data/index/<version>/vectors/ has the .npy files): build the FAISS files and log
the index in MLflow.
"""

import argparse
import json
import sys
from pathlib import Path

import mlflow

from medassist.index import build
from medassist.settings import CONFIG_DIR, load_settings

ROOT = Path(__file__).resolve().parents[1]


def snapshot_ids():
    state = {}
    for name in ("openfda_label", "ddinter"):
        dates = sorted(p.name for p in (ROOT / "data" / "raw" / name).iterdir())
        state[name] = dates[-1]
    return state


def log_mlflow(folder, meta, models):
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("medassist-index")
    with mlflow.start_run(run_name=f"index-{meta['version']}"):
        mlflow.log_params({**meta["config"], **meta["snapshot"], **models,
                           "index_version": meta["version"]})  # fmt: skip
        mlflow.log_metrics({k: meta[k] for k in ("chunks", "distinct_texts", "labels",
                                                  "ingredient_sets")})  # fmt: skip
        mlflow.log_artifact(str(folder / "meta.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/processed/medassist.duckdb")
    args = parser.parse_args()

    keys = ("chunk_chars", "overlap_chars", "min_chunk_chars", "max_ingredients")
    settings = load_settings().retrieval.model_dump()
    cfg = {k: settings[k] for k in keys}
    scope_file = CONFIG_DIR / "scope_ingredients.csv"
    picked, chunks = build.make_chunks(args.db, "data/processed/kb", scope_file, cfg)
    folder, meta = build.write_chunks(chunks, cfg, snapshot_ids())
    meta["labels_picked"] = len(picked)
    build.write_bm25(folder, chunks)
    print(json.dumps(meta, indent=2))

    made = {name: build.write_faiss(folder, name) for name in build.VECTOR_FILES}
    if not any(i is not None for i in made.values()):
        print(f"\nNo vectors yet. Embed {folder / 'texts.parquet'} with scripts/embed_remote.py")
        print(f"and put the .npy files in {folder / 'vectors'}, then run this script again.")
        return 0
    from medassist.index import embed

    for name, make in (("medcpt", embed.medcpt_article), ("bge", embed.bge_passage)):
        if made[name] is not None:
            low = build.check_vectors(folder, name, make())
            print(f"{name}: lowest cosine to a local re-embedding of 48 chunks: {low:.4f}")
            if low < 0.98:
                raise SystemExit(f"{name} vectors do not match a local re-embedding")
    models = {"dense_models": "MedCPT-Article/Query-Encoder, bge-small-en-v1.5",
              "reranker": "MedCPT-Cross-Encoder"}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    log_mlflow(folder, meta, models)
    print("faiss:", {k: (v.ntotal if v else None) for k, v in made.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
