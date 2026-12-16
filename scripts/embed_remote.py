"""Embed the distinct chunk texts on a machine with a GPU (for example a free Kaggle notebook).

Usage: python embed_remote.py texts.parquet out_dir [models_dir]
With models_dir the models are read from models_dir/<name> instead of being downloaded.
Needs torch, transformers, pandas, pyarrow. Writes medcpt_article.npy and bge_small.npy,
one row per row of texts.parquet, in the same order.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

JOBS = [
    ("ncbi/MedCPT-Article-Encoder", "medcpt_article.npy", False),
    ("BAAI/bge-small-en-v1.5", "bge_small.npy", True),
]


def embed(model_id, texts, normalize, batch=128):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    if device == "cuda":
        model = model.half()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            idx = order[i : i + batch]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=512, padding=True,
                      return_tensors="pt").to(device)  # fmt: skip
            vec = model(**enc).last_hidden_state[:, 0, :].float()
            if normalize:
                vec = torch.nn.functional.normalize(vec, dim=-1)
            out[idx] = vec.cpu().numpy()
    return out


def main(texts_path, out_dir, models_dir=None):
    texts = pd.read_parquet(texts_path).sort_values("vec_id").text.tolist()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for model_id, name, normalize in JOBS:
        t0 = time.time()
        source = str(Path(models_dir) / model_id.split("/")[1]) if models_dir else model_id
        vectors = embed(source, texts, normalize)
        np.save(Path(out_dir) / name, vectors)
        print(model_id, vectors.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
