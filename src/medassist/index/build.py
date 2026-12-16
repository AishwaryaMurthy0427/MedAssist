"""Build the versioned retrieval index: chunks, BM25, vector inputs, FAISS."""

import hashlib
import json
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd

from medassist.index import bm25 as bm25_mod
from medassist.index import faiss_store
from medassist.index.chunk import chunk_frame
from medassist.index.select import select

INDEX_DIR = Path("data/index")
VECTOR_FILES = {"medcpt": "medcpt_article.npy", "bge": "bge_small.npy"}


def version_of(chunks, cfg):
    h = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode())
    h.update(chunks.chunk_id.str.cat(chunks.text_hash, sep="|").str.cat(sep="\n").encode())
    return h.hexdigest()[:10]


def make_chunks(db_path, kb_dir, scope_file, cfg):
    picked, sections = select(db_path, kb_dir, scope_file, cfg["max_ingredients"])
    chunks = chunk_frame(sections, cfg["chunk_chars"], cfg["overlap_chars"], cfg["min_chunk_chars"])
    chunks = chunks.sort_values("chunk_id").reset_index(drop=True)
    return picked, chunks


def write_chunks(chunks, cfg, snapshot):
    ver = version_of(chunks, cfg)
    folder = INDEX_DIR / ver
    folder.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(folder / "chunks.parquet")
    texts = chunks.drop_duplicates("vec_id")[["vec_id", "text"]].sort_values("vec_id")
    texts.to_parquet(folder / "texts.parquet")
    meta = {"version": ver, "config": cfg, "snapshot": snapshot, "chunks": len(chunks),
            "distinct_texts": len(texts), "labels": chunks.set_id.nunique(),
            "ingredient_sets": chunks.set_key.nunique()}  # fmt: skip
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return folder, meta


def write_bm25(folder, chunks):
    index = bm25_mod.build(chunks.text.tolist())
    index.save(str(folder / "bm25"))
    return index


def load_bm25(folder):
    return bm25s.BM25.load(str(folder / "bm25"), load_corpus=False)


def write_faiss(folder, name):
    """Build the FAISS file from vectors/<name>.npy. Returns None when the vectors are missing."""
    path = folder / "vectors" / VECTOR_FILES[name]
    if not path.exists():
        return None
    vectors = np.load(path)
    texts = pd.read_parquet(folder / "texts.parquet")
    if len(vectors) != len(texts):
        raise ValueError(f"{path} has {len(vectors)} rows, expected {len(texts)}")
    import faiss

    index = faiss_store.build(vectors)
    faiss.write_index(index, str(folder / f"{name}.faiss"))
    return index


def check_vectors(folder, name, encoder, n=48, seed=0):
    """Re-embed n texts here and return the lowest cosine against the stored vectors."""
    texts = pd.read_parquet(folder / "texts.parquet").sort_values("vec_id").reset_index(drop=True)
    vectors = np.load(folder / "vectors" / VECTOR_FILES[name])
    pick = texts.sample(n, random_state=seed)
    mine = encoder.encode(pick.text.tolist())
    theirs = vectors[pick.index.to_numpy()]
    cos = (mine * theirs).sum(1) / np.linalg.norm(mine, axis=1) / np.linalg.norm(theirs, axis=1)
    return float(cos.min())
