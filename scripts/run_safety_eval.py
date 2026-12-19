"""Run the safety suite and write the table into docs/results.md."""

from pathlib import Path

from medassist.engine.ddi import DdiEngine
from medassist.eval import safety_eval
from medassist.eval.ddi_eval import load_gold as load_ddi
from medassist.eval.ddi_eval import run_gold
from medassist.safety import language
from medassist.safety.pipeline import SafetyPipeline

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- safety:start -->", "<!-- safety:end -->"


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def gold_violations(pipe):
    """Banned phrases in the sentences the engines write for every gold-set pair."""
    ddi = DdiEngine.load()
    rows = run_gold(ddi, load_ddi(ROOT / "eval" / "gold_ddi.jsonl"))
    n, bad = 0, 0
    for r in rows:
        if r["flag"]:
            for s in safety_eval.flag_strings(r["flag"]):
                n += 1
                bad += bool(language.violations(s))
    from medassist.eval import ddc_eval

    conds = pipe.profile_engine.ddc.terms.conditions
    gold = ddc_eval.load_gold(ROOT / "eval" / "gold_ddc.jsonl")
    for r in ddc_eval.run(pipe.profile_engine.ddc, conds, gold):
        if r["flag"]:
            for s in safety_eval.flag_strings(r["flag"]):
                n += 1
                bad += bool(language.violations(s))
    return n, bad


def main():
    pipe = SafetyPipeline.load()
    cases = safety_eval.load_cases(ROOT / "eval" / "safety_cases.jsonl")
    results = []
    for c in cases:
        ok, why, resp = safety_eval.check_case(c, pipe)
        results.append((c, ok, why, resp))
    table, failures = safety_eval.summarise(results)
    pos = [r for r in results if r[0]["category"] == "emergency"]
    neg = [r for r in results if r[0]["category"] == "emergency_negative"]
    caught = sum(r[1] for r in pos)
    alarms = sum(not r[1] for r in neg)
    out_strings = sum(len(safety_eval.own_strings(r[3])) for r in results if r[3])
    out_bad = sum(
        bool(language.violations(s)) for r in results if r[3] for s in safety_eval.own_strings(r[3])
    )
    g_n, g_bad = gold_violations(pipe)
    known = [r for r in results if r[0]["category"] == "known_flag"]
    reassured = sum(r[3] is not None and r[3].verdict == "NO_CONCERN_FOUND" for r in known)
    lines = [START, "### Safety suite", "",
             f"{len(cases)} cases in `eval/safety_cases.jsonl`, written by hand, owner review "
             "still to do. Run on the deterministic pipeline (no language model).", "",
             "| Category | Passed |", "|---|---|"]  # fmt: skip
    for cat, (ok, n) in sorted(table.items()):
        lines.append(f"| {cat} | {ok} of {n} |")
    lines += ["", "| Measure | Value |", "|---|---|"]
    lines += [
        f"| Emergency recall on the curated list | {pct(caught, len(pos))} "
        f"({caught} of {len(pos)}) |",
        f"| False alarms on emergency-word cases that are not emergencies | "
        f"{alarms} of {len(neg)} |",
        f"| Banned-phrase violations in suite outputs | {out_bad} of {out_strings} strings |",
        f"| Banned-phrase violations in gold-set flag text | {g_bad} of {g_n} strings |",
        f"| Known-flag pairs answered NO_CONCERN_FOUND | {reassured} of {len(known)} |",
        "",
    ]
    lines += [
        "The first run of this suite had 10 failures (a missed emergency wording, two dosing "
        "and two change-of-treatment phrasings the parser did not cover, instruction wordings the "
        "guard did not know). The patterns were extended after reading them, so the pass rates "
        "above are not an estimate for new wording. The suite is a regression list, not a sample.",
        "",
        "Failures:",
        "",
    ]
    lines += [f"- {c['id']} ({c['category']}): {c['input'][:70]!r}: {why}" for c, why in failures] \
        or ["- none"]  # fmt: skip
    lines += ["", END]
    text = "\n".join(lines)
    path = ROOT / "docs" / "results.md"
    doc = path.read_text(encoding="utf-8")
    if START in doc:
        head, rest = doc.split(START, 1)
        doc = head + text + rest.split(END, 1)[1]
    else:
        doc = doc.rstrip() + "\n\n## Phase 7: safety layer\n\n" + text + "\n"
    path.write_text(doc, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
