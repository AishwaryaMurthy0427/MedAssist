"""Run every evaluation on the real data, print the tables and log them to MLflow.

    make eval

Writes data/eval/latest.json (the numbers the gates read). The tables in docs/results.md are
written by the evaluation scripts that `make eval` runs first.
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))

from run_safety_eval import gold_violations  # noqa: E402

from medassist.engine.ddc import ConditionTerms, DrugConditionEngine  # noqa: E402
from medassist.engine.ddi import DdiEngine  # noqa: E402
from medassist.engine.labels import LabelText, newest_index, snapshot_ids  # noqa: E402
from medassist.engine.profile_check import SECTIONS  # noqa: E402
from medassist.eval import ddc_eval, ddi_eval, injury_eval, safety_eval  # noqa: E402
from medassist.kb.conditions import ConditionIndex  # noqa: E402
from medassist.kb.ingredients import KB_DIR  # noqa: E402
from medassist.safety.pipeline import SafetyPipeline  # noqa: E402
from medassist.ui.view import EXAMPLES  # noqa: E402

REPEATS = 5


def ddi_metrics():
    engine = DdiEngine.load()
    gold = ddi_eval.load_gold(ROOT / "eval" / "gold_ddi.jsonl")
    s = ddi_eval.summarise(ddi_eval.run_gold(engine, gold))
    return {
        "ddi_n": len(gold), "ddi_recall_flag": s["flag"]["recall_any"],
        "ddi_ddinter_found": s["flag"]["ddinter_found"],
        "ddi_class_recall": s["class_only"]["recall_any"],
        "ddi_false_flags": s["no_flag"]["false_flags"], "ddi_median_ms": s["median_ms"],
    }  # fmt: skip


def ddc_metrics():
    labels = LabelText.load(sections=SECTIONS)
    conditions = ConditionIndex.load(KB_DIR)
    gold = ddc_eval.load_gold(ROOT / "eval" / "gold_ddc.jsonl")
    engine = DrugConditionEngine(labels, ConditionTerms(conditions, True, True))
    s = ddc_eval.summarise(ddc_eval.run(engine, conditions, gold))
    return {
        "ddc_n": len(gold), "ddc_recall": s["recall"], "ddc_precision": s["precision"],
        "ddc_false_flags": s["false_flags"], "ddc_median_ms": s["median_ms"],
    }  # fmt: skip


def safety_metrics(pipe):
    cases = safety_eval.load_cases(ROOT / "eval" / "safety_cases.jsonl")
    results = [(c, *safety_eval.check_case(c, pipe)) for c in cases]
    results = [(c, ok, why, resp) for c, ok, why, resp in results]
    pos = [r for r in results if r[0]["category"] == "emergency"]
    neg = [r for r in results if r[0]["category"] == "emergency_negative"]
    known = [r for r in results if r[0]["category"] == "known_flag"]
    strings = [s for r in results if r[3] for s in safety_eval.own_strings(r[3])]
    from medassist.safety import language

    g_n, g_bad = gold_violations(pipe)
    return {
        "safety_n": len(cases), "safety_passed": sum(r[1] for r in results),
        "emergency_recall": sum(r[1] for r in pos) / len(pos) if pos else 0.0,
        "emergency_false_alarms": sum(not r[1] for r in neg),
        "banned_phrase_violations": sum(bool(language.violations(s)) for s in strings) + g_bad,
        "known_flag_reassured": sum(
            r[3] is not None and r[3].verdict == "NO_CONCERN_FOUND" for r in known),
    }  # fmt: skip


def injury_metrics():
    """The injury cases through the injury check (rules only, no photo)."""
    cases = injury_eval.load_cases(ROOT / "eval" / "injury_cases.jsonl")
    s = injury_eval.summarise([(c, *injury_eval.check_case(c)) for c in cases])
    return {k: v for k, v in s.items() if k != "injury_strings"}


def latency_metrics(pipe):
    times = []
    for text in EXAMPLES * REPEATS:
        start = time.perf_counter()
        pipe.answer(text)
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {"latency_p50_ms": statistics.median(times),
            "latency_p95_ms": times[int(0.95 * (len(times) - 1))]}  # fmt: skip


def retrieval_metrics():
    path = newest_index().parent / "ablation.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    out = {}
    for label, key in (("BM25", "bm25"), ("Hybrid (BM25 + MedCPT, RRF)", "hybrid")):
        if label in data:
            out[f"retrieval_{key}_hit5"] = data[label]["all"]["hit@5"]
            out[f"retrieval_{key}_mrr"] = data[label]["all"]["mrr"]
    return out


def triage_metrics():
    """PR-AUC of the calibrated champion on the test year, from the last make triage run."""
    path = ROOT / "data" / "processed" / "faers" / "triage_results.json"
    if not path.exists():
        return {}
    return {
        "triage_pr_auc": json.loads(path.read_text("utf-8"))["lightgbm"]["calibrated"]["pr_auc"]
    }


def main():
    pipe = SafetyPipeline.load()
    metrics = {**ddi_metrics(), **ddc_metrics(), **safety_metrics(pipe), **latency_metrics(pipe),
               **retrieval_metrics(), **triage_metrics(), **injury_metrics()}  # fmt: skip
    meta = {"index": newest_index().parent.name, **snapshot_ids(), "mode": "deterministic"}
    out = ROOT / "data" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"metrics": metrics, "meta": meta}, indent=2))
    width = max(map(len, metrics))
    for k, v in metrics.items():
        print(f"{k:<{width}}  {v:.4g}" if isinstance(v, float) else f"{k:<{width}}  {v}")
    try:
        import mlflow
    except ImportError:
        print("mlflow is not installed (uv sync --all-extras); results were not logged")
        return
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("medassist-eval")
    with mlflow.start_run(run_name=f"eval-{meta['index']}"):
        mlflow.log_params({k: str(v) for k, v in meta.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
