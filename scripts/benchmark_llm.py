"""Compare local models on the two jobs the LLM layer has: reading a message and explaining flags.

    uv run python scripts/benchmark_llm.py --model llama3.2:3b

Parse: eval/gold_parse.jsonl. Rules alone and rules plus model are scored on the same sentences.
Explain: 30 flagged requests from the DDI and drug-condition gold sets; each model text goes
through llm/verify.py. Results go to data/benchmarks/ and to MLflow (data/mlflow.db).
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlflow
import requests

from medassist.llm.client import LLMError, OllamaClient
from medassist.llm.explain import LLMExplainer
from medassist.llm.extract import LLMParser
from medassist.nlu.parser import rule_parser
from medassist.safety.pipeline import SafetyPipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "benchmarks"


def load(name):
    return [json.loads(x) for x in (ROOT / "eval" / name).read_text("utf-8").splitlines() if x]


def entities(r):
    d = r.profile_delta
    return {
        "asked": sorted({x.set_key for x in r.drugs_asked}),
        "meds": sorted({x.set_key for x in d.current_meds}),
        "allergies": sorted({x.set_key for x in d.allergies}),
        "conditions": len(d.conditions),
    }


def score_parse(parser, cases):
    rows = []
    for c in cases:
        start = time.perf_counter()
        r = parser.parse(c["text"])
        ms = (time.perf_counter() - start) * 1000
        got = entities(r)
        want = {k: c[k] for k in ("asked", "meds", "allergies", "conditions")}
        rows.append({"id": c["id"], "ok": got == want, "ms": ms, "got": got, "want": want,
                     "parser": r.parser})  # fmt: skip
    return rows


def explain_cases(pipe, n):
    """n flagged requests: two thirds from the DDI gold set, the rest from the condition set."""
    ddi = [x for x in load("gold_ddi.jsonl") if x["expected"] == "flag"]
    ddc = [x for x in load("gold_ddc.jsonl") if x["expected"] in ("CONTRAINDICATED", "BOXED")]
    groups = [
        ([f"Can I take {x['a']} with {x['b']}?" for x in ddi], n * 2 // 3),
        ([f"I have {x['condition']}. Is {x['drug']} a problem?" for x in ddc], n - n * 2 // 3),
    ]
    out, seen = [], set()
    for texts, want in groups:
        got = 0
        for text in texts:
            if got == want:
                break
            if text in seen:
                continue
            seen.add(text)
            resp = pipe.answer(text)
            if resp.flags:
                out.append((text, resp))
                got += 1
    return out


def ollama_memory_mb():
    """Memory Ollama reports for the loaded model, in MB."""
    try:
        models = requests.get("http://localhost:11434/api/ps", timeout=5).json()["models"]
    except (requests.RequestException, KeyError, ValueError):
        return None
    return sum(m.get("size", 0) for m in models) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--explain", type=int, default=30)
    ap.add_argument("--no-parse", action="store_true")
    a = ap.parse_args()
    client = OllamaClient(a.model, timeout=180)
    if not client.available():
        raise SystemExit(f"model {a.model} is not available in Ollama")
    pipe = SafetyPipeline.load()
    result = {"model": a.model}

    if not a.no_parse:
        cases = load("gold_parse.jsonl")
        rules = score_parse(rule_parser(), cases)
        both = score_parse(LLMParser(rule_parser(), client, retries=1, timeout=180), cases)
        result["parse"] = {"n": len(cases), "rules_ok": sum(r["ok"] for r in rules),
                           "llm_rules_ok": sum(r["ok"] for r in both),
                           "llm_median_ms": statistics.median(r["ms"] for r in both),
                           "fallbacks": sum(r["parser"] == "rules-fallback" for r in both),
                           "rows": both}  # fmt: skip
        print("parse", {k: v for k, v in result["parse"].items() if k != "rows"}, flush=True)

    flagged = explain_cases(pipe, a.explain)
    ex = LLMExplainer(client, retries=0, timeout=180)
    rows = []
    for text, resp in flagged:
        start = time.perf_counter()
        _, source, notes = ex.explain(resp)
        rows.append({"text": text, "source": source, "notes": notes,
                     "ms": (time.perf_counter() - start) * 1000})  # fmt: skip
        print(len(rows), source, notes[:1], flush=True)
    result["explain"] = {"n": len(rows), "passed": sum(r["source"] == "llm" for r in rows),
                         "median_ms": statistics.median(r["ms"] for r in rows),
                         "rows": rows}  # fmt: skip
    result["ollama_mb"] = ollama_memory_mb()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"llm_{a.model.replace(':', '_')}.json").write_text(json.dumps(result, indent=1))
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("medassist-llm")
    with mlflow.start_run(run_name=f"bench-{a.model}"):
        mlflow.log_param("model", a.model)
        m = {"explain_n": result["explain"]["n"], "explain_passed": result["explain"]["passed"],
             "explain_median_ms": result["explain"]["median_ms"],
             "ollama_mb": result["ollama_mb"] or 0}  # fmt: skip
        if "parse" in result:
            p = result["parse"]
            m |= {
                "parse_n": p["n"],
                "parse_rules_ok": p["rules_ok"],
                "parse_llm_rules_ok": p["llm_rules_ok"],
                "parse_llm_median_ms": p["llm_median_ms"],
                "parse_fallbacks": p["fallbacks"],
            }
        mlflow.log_metrics(m)
    print(json.dumps({k: v for k, v in m.items()}, indent=1))


if __name__ == "__main__":
    try:
        main()
    except LLMError as err:
        raise SystemExit(str(err)) from err
