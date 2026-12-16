"""Metrics for the interaction engine on eval/gold_ddi.jsonl and on random pairs."""

import json
import random
import statistics
import time
from pathlib import Path

LABEL_NAME = {"both", "label_only"}
LABEL_CLASS = {"label_class_only", "ddinter_and_label_class"}
DDINTER = {"both", "ddinter_only", "ddinter_and_label_class"}


def load_gold(path):
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line
    ]


def run_gold(engine, gold):
    """One row per gold item with the engine's flag fields (None when it did not flag)."""
    rows = []
    for g in gold:
        start = time.perf_counter()
        flag = engine.check_pair(g["a"], g["b"])
        ms = (time.perf_counter() - start) * 1000
        rows.append({**g, "flag": flag, "ms": ms,
                     "agreement": flag.agreement if flag else None,
                     "severity": flag.severity if flag else None,
                     "confidence": flag.confidence if flag else None})  # fmt: skip
    return rows


def rate(hits, total):
    return hits / total if total else 0.0


def summarise(rows):
    out = {}
    flag = [r for r in rows if r["expected"] == "flag"]
    cls = [r for r in rows if r["expected"] == "class_only"]
    none = [r for r in rows if r["expected"] == "no_flag"]
    out["flag"] = {
        "n": len(flag),
        "recall_any": rate(sum(r["flag"] is not None for r in flag), len(flag)),
        "label_found": rate(sum(r["agreement"] in LABEL_NAME for r in flag), len(flag)),
        "ddinter_found": rate(sum(r["agreement"] in DDINTER for r in flag), len(flag)),
        "both": rate(sum(r["agreement"] == "both" for r in flag), len(flag)),
        "serious": rate(sum(r["severity"] == "SERIOUS" for r in flag), len(flag)),
    }
    out["class_only"] = {
        "n": len(cls),
        "recall_any": rate(sum(r["flag"] is not None for r in cls), len(cls)),
        "class_found": rate(sum(r["agreement"] in LABEL_CLASS for r in cls), len(cls)),
        "found_by_name": rate(sum(r["agreement"] in LABEL_NAME for r in cls), len(cls)),
        "ddinter_found": rate(sum(r["agreement"] in DDINTER for r in cls), len(cls)),
    }
    out["no_flag"] = {
        "n": len(none),
        "false_flags": sum(r["flag"] is not None for r in none),
        "false_flag_rate": rate(sum(r["flag"] is not None for r in none), len(none)),
    }
    out["median_ms"] = statistics.median(r["ms"] for r in rows) if rows else 0.0
    return out


def sample_agreement(engine, keys, n, seed=7):
    """Random pairs of indexed drugs: how often each source speaks and how often both do."""
    rng = random.Random(seed)
    seen, counts = set(), {"pairs": 0, "ddinter": 0, "label_name": 0, "both": 0, "label_class": 0}
    start = time.perf_counter()
    while counts["pairs"] < n and len(seen) < n * 20:
        a, b = rng.sample(keys, 2)
        if (a, b) in seen or (b, a) in seen:
            continue
        seen.add((a, b))
        counts["pairs"] += 1
        f = engine.check_pair(a, b)
        if f is None:
            continue
        counts["ddinter"] += f.agreement in DDINTER
        counts["label_name"] += f.agreement in LABEL_NAME
        counts["both"] += f.agreement == "both"
        counts["label_class"] += f.agreement in LABEL_CLASS
    counts["seconds"] = time.perf_counter() - start
    return counts
