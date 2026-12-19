"""Run the drug-condition engine on the gold set and write the table into docs/results.md."""

from pathlib import Path

from medassist.engine.ddc import ConditionTerms, DrugConditionEngine
from medassist.engine.labels import LabelText, newest_index, snapshot_ids
from medassist.engine.profile_check import SECTIONS
from medassist.eval import ddc_eval
from medassist.kb.conditions import ConditionIndex
from medassist.kb.ingredients import KB_DIR
from medassist.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- ddc:start -->", "<!-- ddc:end -->"
TOP_K = 10


def pct(x):
    return f"{100 * x:.0f}%"


def population_catches(labels, missed):
    """Misses on kidney or liver conditions that the renal or hepatic population check quotes."""
    from medassist.engine.population import PopulationEngine

    pop = PopulationEngine(labels)
    kinds = {"kidney disease": "renal", "liver disease": "hepatic"}
    todo = [r for r in missed if r["condition"] in kinds]
    got = sum(pop.check(r["drug"], r["drug"], kinds[r["condition"]])[0] is not None
              and pop.check(r["drug"], r["drug"], kinds[r["condition"]])[0].agreement
              == "label_strong" for r in todo)  # fmt: skip
    return got, len(todo)


def population_table(labels):
    """Share of the first 200 scope drugs with label text for each population kind."""
    import pandas as pd

    from medassist.engine.population import KINDS, PopulationEngine

    scope = pd.read_csv(ROOT / "configs" / "scope_ingredients.csv").ingredient.str.lower()
    keys = [k for k in scope if labels.has_label(k) and " + " not in k][:200]
    pop = PopulationEngine(labels)
    out = ["", f"Population check on {len(keys)} indexed single-ingredient drugs (label text "
           "found, and found in the contraindications, boxed warning or warnings sections):", "",
           "| Kind | Label text found | In a strong section |", "|---|---|---|"]  # fmt: skip
    for kind in KINDS:
        flags = [pop.check(k, k, kind)[0] for k in keys]
        found = [f for f in flags if f]
        strong = [f for f in found if f.agreement == "label_strong"]
        out.append(f"| {kind} | {pct(len(found) / len(keys))} | {pct(len(strong) / len(keys))} |")
    return out


def main():
    labels = LabelText.load(sections=SECTIONS)
    conditions = ConditionIndex.load(KB_DIR)
    gold = ddc_eval.load_gold(ROOT / "eval" / "gold_ddc.jsonl")
    variants = {}
    for name, syn, wide in [("Condition name only", False, False),
                            ("+ MeSH synonyms", True, False),
                            ("+ MeSH synonyms and broader terms", True, True)]:  # fmt: skip
        engine = DrugConditionEngine(labels, ConditionTerms(conditions, syn, wide))
        variants[name] = ddc_eval.run(engine, conditions, gold)
    # retrieval first, then gating, on the same synonym and broader terms
    retriever = Retriever(newest_index().parent)
    engine = DrugConditionEngine(labels, ConditionTerms(conditions, True, True))

    def allowed(g, ref):
        direct, wide = engine.terms.terms(ref)
        hits = retriever.retrieve(g["drug"], section_types=list(SECTIONS), k=TOP_K,
                                  query_terms=" ".join(direct + wide), mode="bm25")  # fmt: skip
        return {h.chunk_id for h in hits}

    variants[f"Retrieval (BM25 top {TOP_K}) then gating"] = ddc_eval.run(
        engine, conditions, gold, allowed
    )
    snap = snapshot_ids()
    n_pos = sum(g["expected"] != "none" for g in gold)
    lines = [START, "### Drug-condition engine on the gold set", "",
             f"Gold set: {len(gold)} cases ({n_pos} expected flags, {len(gold) - n_pos} expected "
             "no flag), built from raw label fields with hand-written condition patterns, not "
             "from MeSH terms. Review status: reviewed false for every item. Label snapshot "
             f"{snap.get('openfda_label')}. Local CPU, label text already in memory.", "",
             "| Variant | Recall | Precision | False flags on no-flag cases | Median ms |",
             "|---|---|---|---|---|"]  # fmt: skip
    for name, rows in variants.items():
        s = ddc_eval.summarise(rows)
        lines.append(f"| {name} | {pct(s['recall'])} of {s['n_pos']} | {pct(s['precision'])} | "
                     f"{s['false_flags']} of {s['n_neg']} | {s['median_ms']:.1f} |")  # fmt: skip
    best = variants["+ MeSH synonyms and broader terms"]
    s = ddc_eval.summarise(best)
    lines += ["", "By expected class, with synonyms and broader terms:", "",
              "| Expected class | n | Found | Found as SERIOUS | Found at least as strong |",
              "|---|---|---|---|---|"]  # fmt: skip
    for k in ddc_eval.FLAGGED:
        c = s[k]
        lines.append(f"| {k} | {c['n']} | {pct(c['found'])} | {pct(c['serious'])} | "
                     f"{pct(c['at_least_as_strong'])} |")  # fmt: skip
    lines += [
        "",
        "Misses (expected flag, engine returned nothing), with synonyms and broader "
        "terms, misses first because a missed flag is the costly error:",
        "",
    ]
    lines += [
        f"- {r['drug']} + {r['condition']} (expected {r['expected']})"
        for r in ddc_eval.misses(best)
    ] or ["- none"]
    lines += ["", "Expected CONTRAINDICATED or BOXED but graded below SERIOUS:", ""]
    lines += [
        f"- {r['drug']} + {r['condition']} (expected {r['expected']}, got {r['got']}, "
        f"{r['flag'].agreement})"
        for r in ddc_eval.weak(best)
    ] or ["- none"]
    false = [r for r in best if r["expected"] == "none" and r["flag"] is not None]
    lines += ["", "False flags on no-flag cases (alert fatigue), with their reasons:", ""]
    lines += [
        f"- {r['drug']} + {r['condition']}: {r['flag'].why_flagged} "
        f"({r['flag'].severity}, {r['flag'].confidence})"
        for r in false
    ] or ["- none"]
    lines += population_table(labels)
    caught = population_catches(labels, ddc_eval.misses(best))
    lines += [
        "",
        f"Of the misses on kidney disease and liver disease, {caught[0]} of {caught[1]} "
        "are quoted by the population engine when the profile also carries renal or hepatic "
        "status (the parser sets that status from a kidney or liver condition).",
        "",
        END,
    ]
    text = "\n".join(lines)
    path = ROOT / "docs" / "results.md"
    doc = path.read_text(encoding="utf-8")
    if START in doc:
        head, rest = doc.split(START, 1)
        doc = head + text + rest.split(END, 1)[1]
    else:
        doc = (
            doc.rstrip()
            + "\n\n## Phase 6: condition, allergy and population engine\n\n"
            + text
            + "\n"
        )
    path.write_text(doc, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
