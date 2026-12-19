"""Run the interaction engine on the gold set and write the table into docs/results.md."""

from pathlib import Path

import pandas as pd

from medassist.engine.ddi import DdiEngine
from medassist.engine.labels import snapshot_ids
from medassist.eval.ddi_eval import load_gold, run_gold, sample_agreement, summarise

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- ddi:start -->", "<!-- ddi:end -->"
SAMPLE = 3000


def pct(x):
    return f"{100 * x:.0f}%"


def block(gold, rows, s, sample, pop):
    snap = snapshot_ids()
    kinds = {k: sum(g["expected"] == k for g in gold) for k in ("flag", "class_only", "no_flag")}
    f, c, n = s["flag"], s["class_only"], s["no_flag"]
    spoken = sample["ddinter"] + sample["label_name"] - sample["both"]
    lines = [
        START,
        "### Interaction engine on the gold set",
        "",
        f"Gold set: {len(gold)} pairs ({kinds['flag']} expected flags, {kinds['class_only']} "
        f"label-mentions-class-only, {kinds['no_flag']} expected no flag), built from raw label "
        "text, not from DDInter. Review status: reviewed false for every item, no pharmacist "
        f"has checked it. Snapshots: labels {snap.get('openfda_label')}, DDInter "
        f"{snap.get('ddinter')}. Machine: the local CPU, one pair at a time, median "
        f"{s['median_ms']:.0f} ms per pair.",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Recall on expected flags, any flag returned | {pct(f['recall_any'])} of {f['n']} |",
        f"| Expected flags found by the label cross-reference | {pct(f['label_found'])} |",
        f"| Expected flags with a DDInter record | {pct(f['ddinter_found'])} |",
        f"| Expected flags found by both sources | {pct(f['both'])} |",
        f"| Expected flags graded SERIOUS | {pct(f['serious'])} |",
        f"| Class-only items: any flag returned | {pct(c['recall_any'])} of {c['n']} |",
        f"| Class-only items: label class text found | {pct(c['class_found'])} |",
        f"| Class-only items with a DDInter record | {pct(c['ddinter_found'])} |",
        f"| False flags on expected no-flag pairs | {n['false_flags']} of {n['n']} "
        f"({pct(n['false_flag_rate'])}) |",
        "",
        f"Source agreement on {sample['pairs']} random pairs of indexed drugs "
        f"({pop} drugs, fixed seed): {sample['ddinter']} pairs have a DDInter record, "
        f"{sample['label_name']} have a label that names the other drug, {sample['both']} have "
        f"both, {sample['label_class']} have a class-only label mention. Of the "
        f"{spoken} pairs where DDInter or a label names the other drug, {sample['both']} "
        f"({pct(sample['both'] / spoken if spoken else 0)}) have both.",
        "",
        "Recall on expected flags is high by construction: those pairs were chosen because raw "
        "label text names the other drug, and the engine reads the same kind of text, so the row "
        "checks chunking and name matching, not clinical truth. The informative rows are the "
        "DDInter record rate, the class-only rows, the no-flag row and the random-pair agreement.",
        "",
        "The class-only rows depend on `configs/class_aliases.csv`, a list of the wordings labels "
        "use for FDA classes (for example NSAIDs, SSRIs). I wrote it from the same class words "
        "the gold set uses, so 100% on those rows is by construction. Before the list existed, "
        "62% of the class-only items had their class text found. A class wording that is not in "
        "the list is still missed.",
        "",
        "A missed flag is worse than an extra flag. Misses on expected flags:",
        "",
    ]
    miss = [r for r in rows if r["expected"] == "flag" and r["flag"] is None]
    lines += [f"- {r['a']} + {r['b']}" for r in miss] or ["- none"]
    lines += ["", END]
    return "\n".join(lines)


def main():
    engine = DdiEngine.load()
    gold = load_gold(ROOT / "eval" / "gold_ddi.jsonl")
    rows = run_gold(engine, gold)
    s = summarise(rows)
    scope = pd.read_csv(ROOT / "configs" / "scope_ingredients.csv").ingredient.str.lower()
    keys = [k for k in scope if engine.labels.has_label(k) and " + " not in k][:200]
    sample = sample_agreement(engine, keys, SAMPLE)
    text = block(gold, rows, s, sample, len(keys))
    path = ROOT / "docs" / "results.md"
    doc = path.read_text(encoding="utf-8")
    if START in doc:
        head, rest = doc.split(START, 1)
        doc = head + text + rest.split(END, 1)[1]
    else:
        doc = doc.rstrip() + "\n\n## Phase 5: interaction engine\n\n" + text + "\n"
    path.write_text(doc, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
