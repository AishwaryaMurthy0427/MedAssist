"""Thumbs-down ratings as candidate gold cases. Nothing here is added to a gold set by itself.

The log holds no message text, so a candidate carries what the system returned (intent, verdict,
flag types) and the redacted comment. The owner reproduces the case and decides whether it is a
test.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def candidates(feedback, log):
    """Joined records for every 'down' rating; the log entry is empty if it was not found."""
    by_id = {r.get("request_id"): r for r in log}
    out = []
    for fb in feedback:
        if fb.get("rating") != "down":
            continue
        seen = by_id.get(fb.get("request_id"), {})
        out.append({
            "request_id": fb.get("request_id"), "comment": fb.get("comment", ""),
            "intent": seen.get("intent"), "verdict": seen.get("verdict"),
            "flag_types": seen.get("flag_types", []), "mode": seen.get("mode"),
            "status": "candidate: reproduce the case, then decide; never added automatically",
        })  # fmt: skip
    return out


def export(feedback_path=ROOT / "data" / "feedback.jsonl",
           log_path=ROOT / "data" / "logs" / "requests.jsonl",
           out_path=ROOT / "data" / "feedback_candidates.jsonl"):  # fmt: skip
    rows = candidates(read_jsonl(feedback_path), read_jsonl(log_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows
