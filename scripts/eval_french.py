"""Score the French brand bridge on eval/gold_french.jsonl.

uv run python scripts/eval_french.py

Name level: the name index with the bridge on, one brand at a time. Message level: the rule
parser on "Can I take <brand> with warfarin?". An entry with no expected ingredient must stay
unresolved (the active substance is not in the English label corpus).
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ["MEDASSIST_FRENCH_BRANDS"] = "1"
    from medassist.kb.match import NameIndex
    from medassist.nlu.parser import rule_parser

    gold = [
        json.loads(x)
        for x in (ROOT / "eval" / "gold_french.jsonl").read_text("utf-8").splitlines()
        if x
    ]
    index = NameIndex.load(french=True)
    plain = NameIndex.load(french=False)
    parser = rule_parser()
    rows = []
    for g in gold:
        m = index.resolve(g["brand"])
        got = m.set_key if m.status == "resolved" else None
        before = plain.resolve(g["brand"])
        r = parser.parse(f"Can I take {g['brand']} with warfarin?")
        asked = {d.set_key for d in r.drugs_asked}
        msg = (g["expect"] in asked) if g["expect"] else not (asked - {"warfarin"})
        rows.append({**g, "got": got, "before": before.set_key, "message_ok": msg})
    pos = [r for r in rows if r["expect"]]
    neg = [r for r in rows if not r["expect"]]
    out = {
        "positives": len(pos),
        "resolved_correctly": sum(r["got"] == r["expect"] for r in pos),
        "resolved_wrongly": sum(r["got"] not in (None, r["expect"]) for r in pos),
        "left_unresolved": sum(r["got"] is None for r in pos),
        "resolved_before_bridge": sum(r["before"] == r["expect"] for r in pos),
        "negatives": len(neg),
        "negatives_kept_unresolved": sum(r["got"] is None for r in neg),
        "message_level_ok": sum(r["message_ok"] for r in rows),
        "entries": len(rows),
    }
    print(json.dumps(out, indent=1))
    for r in rows:
        if r["got"] != r["expect"] or not r["message_ok"]:
            print(r)


if __name__ == "__main__":
    main()
