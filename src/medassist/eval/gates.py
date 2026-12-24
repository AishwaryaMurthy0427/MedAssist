"""Quality gates: measured numbers against the thresholds file recorded from a baseline run.

A gate is {"min": x} or {"max": x}. A metric that is missing from the results fails its gate, so
a broken run cannot pass by producing nothing.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
THRESHOLDS = ROOT / "eval" / "thresholds.json"

# Metrics whose direction is fixed: more is better ("min"), or fewer is better ("max").
HIGHER = ["ddi_recall_flag", "ddi_ddinter_found", "ddi_class_recall", "ddc_recall",
          "ddc_precision", "safety_passed", "emergency_recall", "retrieval_bm25_hit5",
          "retrieval_bm25_mrr", "retrieval_hybrid_hit5", "retrieval_hybrid_mrr",
          "triage_pr_auc", "injury_passed", "injury_redflag_recall"]  # fmt: skip
LOWER = ["ddi_false_flags", "ddc_false_flags", "emergency_false_alarms",
         "banned_phrase_violations", "known_flag_reassured", "injury_under_escalated",
         "injury_banned_phrases"]  # fmt: skip
LATENCY = ["latency_p95_ms"]
LATENCY_FACTOR = 3.0  # a policy choice: latency may grow to three times the recorded value


def load(path=THRESHOLDS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def floor3(x):
    return math.floor(x * 1000) / 1000


def record(metrics):
    """Gates from a baseline run: every rate may not drop, every error count may not rise."""
    gates = {}
    for name in HIGHER:
        if name in metrics:
            gates[name] = {"min": floor3(metrics[name]), "baseline": metrics[name]}
    for name in LOWER:
        if name in metrics:
            gates[name] = {"max": metrics[name], "baseline": metrics[name]}
    for name in LATENCY:
        if name in metrics:
            gates[name] = {"max": round(metrics[name] * LATENCY_FACTOR, 1),
                           "baseline": round(metrics[name], 1)}  # fmt: skip
    return gates


def check(metrics, gates):
    """List of (name, value, rule) for every gate that fails."""
    failures = []
    for name, rule in gates.items():
        value = metrics.get(name)
        if value is None:
            failures.append((name, None, "missing from the results"))
        elif "min" in rule and value < rule["min"]:
            failures.append((name, value, f"below the minimum {rule['min']}"))
        elif "max" in rule and value > rule["max"]:
            failures.append((name, value, f"above the maximum {rule['max']}"))
    return failures
