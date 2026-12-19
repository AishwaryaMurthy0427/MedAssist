"""Read the request log (hashed, no message text) and summarise it."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "data" / "logs" / "requests.jsonl"
COLUMNS = ["request_id", "intent", "verdict", "latency_ms", "n_drugs", "n_unresolved", "n_flags",
           "top_severity", "explanation_source", "mode", "date"]  # fmt: skip


def read(path=DEFAULT):
    path = Path(path)
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    for col in COLUMNS:
        if col not in df:
            df[col] = None
    return df


def summarise(df):
    """Shares and counts for the weekly report. Empty input gives n = 0."""
    n = len(df)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "intent_mix": df["intent"].value_counts(normalize=True).round(3).to_dict(),
        "verdict_mix": df["verdict"].value_counts(normalize=True).round(3).to_dict(),
        "unresolved_rate": round(float((df["n_unresolved"].fillna(0) > 0).mean()), 3),
        "flag_rate": round(float((df["n_flags"].fillna(0) > 0).mean()), 3),
        "latency_median_ms": round(float(df["latency_ms"].median()), 1),
        "latency_p95_ms": round(float(df["latency_ms"].quantile(0.95)), 1),
    }
