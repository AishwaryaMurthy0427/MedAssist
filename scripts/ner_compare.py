"""Compare a fine-tuned chemical/disease tagger with the rule parser on eval/gold_parse.jsonl.

uv run python scripts/ner_compare.py [data/ner/gold_parse_tags.json]

The tags file holds the tagger output for each message (word, offsets and BIO tags), made on a
GPU session with the winning model. No model weights are needed here.

Task: find the medicine names in a message. The gold set records which medicines a message
names as asked about, currently taken or allergens (a name the person says they no longer
take is not in the gold). Scores are over the union of those names, per message and in total.
The tagger finds spans, not roles, so roles are not compared.
"""

import json
import sys
from pathlib import Path

from medassist.nlp.bio import mentions
from medassist.nlu.parser import rule_parser
from medassist.nlu.schemas import UnresolvedItem

ROOT = Path(__file__).resolve().parents[1]


def prf(found, gold):
    tp, fp, fn = len(found & gold), len(found - gold), len(gold - found)
    return tp, fp, fn


def main():
    parser = rule_parser()
    path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "ner" / "gold_parse_tags.json"
    )
    tagged_by_text = {t["text"]: t for t in json.loads(path.read_text("utf-8"))}
    cases = [
        json.loads(x)
        for x in (ROOT / "eval" / "gold_parse.jsonl").read_text("utf-8").splitlines()
        if x
    ]
    totals = {"rules": [0, 0, 0], "tagger": [0, 0, 0], "rules+tagger": [0, 0, 0]}
    rows = []
    for c in cases:
        gold = set(c["asked"]) | set(c["meds"]) | set(c["allergies"])
        r = parser.parse(c["text"])
        d = r.profile_delta
        rules = ({x.set_key for x in r.drugs_asked} | {x.set_key for x in d.current_meds}
                 | {x.set_key for x in d.allergies})  # fmt: skip
        t = tagged_by_text[c["text"]]
        spans = [m for m in mentions(c["text"], t["words"], t["tags"]) if m[0] == "Chemical"]
        tagged = set()
        for _, text, _, _ in spans:
            got = parser.n.drug(text)
            if not isinstance(got, UnresolvedItem):
                tagged.add(got.set_key)
        both = rules | tagged
        for name, found in (("rules", rules), ("tagger", tagged), ("rules+tagger", both)):
            for i, v in enumerate(prf(found, gold)):
                totals[name][i] += v
        rows.append({"id": c["id"], "gold": sorted(gold), "rules": sorted(rules),
                     "tagger": sorted(tagged), "spans": [m[1] for m in spans]})  # fmt: skip
    out = {}
    for name, (tp, fp, fn) in totals.items():
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3),
                     "recall": round(r, 3)}  # fmt: skip
    out["cases"] = len(cases)
    print(json.dumps(out, indent=1))
    disagree = [r for r in rows if r["tagger"] != r["gold"] or r["rules"] != r["gold"]]
    for r in disagree:
        print(r)


if __name__ == "__main__":
    main()
