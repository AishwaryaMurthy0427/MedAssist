"""Metrics for the drug-condition engine on eval/gold_ddc.jsonl."""

import statistics
import time
from types import SimpleNamespace

from medassist.eval.ddi_eval import load_gold, rate

load_gold = load_gold  # same JSONL reader
FLAGGED = ("CONTRAINDICATED", "BOXED", "WARNING")
RANK = {"CONTRAINDICATED": 3, "BOXED": 3, "WARNING": 2, "MENTION": 1, None: 0}


def engine_class(flag):
    """The class a flag carries, read from its agreement field (label_<class>_<via>)."""
    return flag.agreement.split("_")[1].upper() if flag else None


def make_ref(conditions, text):
    r = conditions.resolve(text)
    ui = r["uis"][0]
    return SimpleNamespace(ui=ui, input=text, name=conditions.name(ui), match=r["match"],
                           status="current")  # fmt: skip


def run(engine, conditions, gold, allowed_for=None):
    """One row per gold item. allowed_for(item, ref) may return a set of chunk ids to gate."""
    rows, refs = [], {}
    for g in gold:
        ref = refs.setdefault(g["condition"], make_ref(conditions, g["condition"]))
        allowed = allowed_for(g, ref) if allowed_for else None
        start = time.perf_counter()
        flag = engine.check(g["drug"], g["drug"], ref, allowed)
        ms = (time.perf_counter() - start) * 1000
        rows.append({**g, "flag": flag, "got": engine_class(flag), "ms": ms})
    return rows


def summarise(rows):
    pos = [r for r in rows if r["expected"] in FLAGGED]
    neg = [r for r in rows if r["expected"] == "none"]
    tp = sum(r["flag"] is not None for r in pos)
    fp = sum(r["flag"] is not None for r in neg)
    out = {
        "n_pos": len(pos), "n_neg": len(neg), "recall": rate(tp, len(pos)),
        "precision": rate(tp, tp + fp), "false_flags": fp,
        "false_flag_rate": rate(fp, len(neg)),
        "median_ms": statistics.median(r["ms"] for r in rows) if rows else 0.0,
    }  # fmt: skip
    for klass in FLAGGED:
        sub = [r for r in pos if r["expected"] == klass]
        out[klass] = {
            "n": len(sub),
            "found": rate(sum(r["flag"] is not None for r in sub), len(sub)),
            "serious": rate(sum(r["flag"] is not None and r["flag"].severity == "SERIOUS"
                                for r in sub), len(sub)),
            "at_least_as_strong": rate(sum(RANK[r["got"]] >= RANK[klass] for r in sub), len(sub)),
        }  # fmt: skip
    return out


def misses(rows):
    return [r for r in rows if r["expected"] in FLAGGED and r["flag"] is None]


def weak(rows):
    """Expected CONTRAINDICATED or BOXED but the engine found less than a serious class."""
    return [r for r in rows if r["expected"] in ("CONTRAINDICATED", "BOXED")
            and r["flag"] is not None and r["flag"].severity != "SERIOUS"]  # fmt: skip
