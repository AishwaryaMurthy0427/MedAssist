"""Dense encoders. MedCPT uses the [CLS] vector and dot product; bge-small is normalised."""

import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder:
    def __init__(self, model_dir, max_len, normalize=False, prefix="", threads=4):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).eval()
        self.max_len, self.normalize, self.prefix = max_len, normalize, prefix

    @torch.inference_mode()
    def encode(self, texts, batch=32, progress=None):
        """Vectors in input order. Texts are sorted by length so batches have little padding."""
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        t0 = time.time()
        for i in range(0, len(texts), batch):
            idx = order[i : i + batch]
            enc = self.tok(
                [self.prefix + texts[j] for j in idx], truncation=True, max_length=self.max_len,
                padding=True, return_tensors="pt",
            )  # fmt: skip
            vec = self.model(**enc).last_hidden_state[:, 0, :]
            if self.normalize:
                vec = torch.nn.functional.normalize(vec, dim=-1)
            out[idx] = vec.numpy()
            if progress:
                progress(i + len(idx), len(texts), time.time() - t0)
        return out


class CrossEncoder:
    def __init__(self, model_dir, max_len=512, threads=4):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
        self.max_len = max_len

    @torch.inference_mode()
    def score(self, query, texts, batch=16):
        scores = []
        for i in range(0, len(texts), batch):
            enc = self.tok(
                [query] * len(texts[i : i + batch]), texts[i : i + batch], truncation=True,
                max_length=self.max_len, padding=True, return_tensors="pt",
            )  # fmt: skip
            scores.extend(self.model(**enc).logits.squeeze(-1).tolist())
        return scores


MODELS = Path("data/models")


def medcpt_article(threads=4):
    return Encoder(MODELS / "MedCPT-Article-Encoder", max_len=512, threads=threads)


def medcpt_query(threads=4):
    return Encoder(MODELS / "MedCPT-Query-Encoder", max_len=64, threads=threads)


def bge_passage(threads=4):
    return Encoder(MODELS / "bge-small-en-v1.5", max_len=512, normalize=True, threads=threads)


def bge_query(threads=4):
    return Encoder(
        MODELS / "bge-small-en-v1.5", max_len=64, normalize=True, prefix=BGE_QUERY_PREFIX,
        threads=threads,
    )  # fmt: skip
