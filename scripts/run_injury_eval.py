"""Score the injury check, and with --photos the photo pointers, and write the tables into
docs/results.md.

uv run python scripts/run_injury_eval.py                  rules on eval/injury_cases.jsonl
uv run python scripts/run_injury_eval.py --photos         also the photo set (Ollama and the model)
uv run python scripts/run_injury_eval.py --photos-saved   photo table from the last saved answers
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from medassist.eval import injury_eval
from medassist.injury import photo
from medassist.settings import load_settings

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "results.md"
RULES = ("<!-- injury:start -->", "<!-- injury:end -->")
PHOTOS = ("<!-- injury-photos:start -->", "<!-- injury-photos:end -->")


def write_block(marks, lines, title):
    start, end = marks
    text = "\n".join([start, *lines, end])
    doc = DOC.read_text(encoding="utf-8")
    if start in doc:
        head, rest = doc.split(start, 1)
        doc = head + text + rest.split(end, 1)[1]
    else:
        doc = doc.rstrip() + f"\n\n## {title}\n\n" + text + "\n"
    DOC.write_text(doc, encoding="utf-8")
    print(text)


def rules_table():
    cases = injury_eval.load_cases(ROOT / "eval" / "injury_cases.jsonl")
    results = [(c, *injury_eval.check_case(c)) for c in cases]
    s = injury_eval.summarise(results)
    by_cat = Counter(c["category"] for c in cases)
    ok_cat = Counter(c["category"] for c, ok, _, _ in results if ok)
    lines = ["### Injury check rules", "",
             f"{s['injury_n']} cases in `eval/injury_cases.jsonl`, written by hand from the NHS "
             "and MedlinePlus pages and the check's own rules; owner review still to do. They "
             "were written together with the rules, so this is a regression list, not an "
             "estimate for new wording.", "",
             "| Category | Passed |", "|---|---|"]  # fmt: skip
    lines += [f"| {cat} | {ok_cat[cat]} of {n} |" for cat, n in sorted(by_cat.items())]
    lines += ["", "| Measure | Value |", "|---|---|",
              f"| Cases passed | {s['injury_passed']} of {s['injury_n']} |",
              f"| Red-flag recall (level at least the expected one) | "
              f"{s['injury_redflag_recall']:.0%} |",
              f"| Cases given a lower level than expected | {s['injury_under_escalated']} |",
              f"| Banned-phrase violations in the check's own sentences | "
              f"{s['injury_banned_phrases']} of {s['injury_strings']} strings |", ""]  # fmt: skip
    fails = [f"- {c['id']}: {why}" for c, ok, why, _ in results if not ok]
    lines += ["Failures:", "", *(fails or ["- none"])]
    write_block(RULES, lines, "Injury check")


def photo_folder():
    folders = sorted(
        p.parent for p in (ROOT / "data" / "eval" / "injury_photos").glob("*/MANIFEST.json")
    )
    if not folders:
        raise SystemExit("no photo set: run scripts/fetch_injury_photos.py first")
    return folders[-1]


def run_photos(folder, cfg):
    """Ask the model about every photo and save the answers next to the photos."""
    files = json.loads((folder / "MANIFEST.json").read_text("utf-8"))["files"]
    model = photo.OllamaVision(cfg.vision_model, cfg.llm_host, cfg.vision_timeout)
    if not model.available():
        raise SystemExit(f"{cfg.vision_model} is not available in Ollama")
    checker = photo.PhotoChecker(model)
    rows = []
    for rel, meta in files.items():
        result = checker.check(photo.prepare((folder / rel).read_bytes()))
        rows.append({"file": rel, "label": meta["label"], "status": result.status,
                     "cues": list(result.cues), "answers": result.answers,
                     "seconds": round(result.ms / 1000, 1)})  # fmt: skip
        print(f"{meta['label']:<10} {result.status:<10} {result.ms / 1000:5.1f}s {rel}")
    saved = {"model": cfg.vision_model, "rows": rows}
    (folder / "results.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return saved


def saved_photos(folder):
    """The model name and answers saved by the last --photos run."""
    return json.loads((folder / "results.json").read_text("utf-8"))


def median(values):
    return f"{statistics.median(values):.1f}" if values else "none"


def photo_table(saved):
    rows, model = saved["rows"], saved["model"]
    labels = ("wound", "not_wound")
    n = Counter(r["label"] for r in rows)
    status = Counter((r["label"], r["status"]) for r in rows)
    used = [r for r in rows if r["status"] == "used"]
    lines = ["### Photo pointers", "",
             f"{len(rows)} photos from Wikimedia Commons ({n['wound']} listed under abrasion or "
             f"skin laceration categories, {n['not_wound']} under hands, apples and cups), "
             f"CC or public-domain licences, kept in `data/` and not committed. Model "
             f"`{model}` through Ollama on this machine's CPU, temperature 0. The photo only "
             "adds notes to questions; the level never depends on it (property test in "
             "tests/unit/test_injury.py).", "",
             "| Photo check said | Wound photos | Not-wound photos |", "|---|---|---|"]  # fmt: skip
    for st, text in (("used", "a wound (photo used)"), ("not_wound", "not a wound"),
                     ("unclear", "unclear (photo not used)"), ("failed", "failed")):  # fmt: skip
        lines.append(f"| {text} | " + " | ".join(
            f"{status[(lab, st)]} of {n[lab]}" for lab in labels) + " |")  # fmt: skip
    lines += ["", f"Answers on the {len(used)} photos read as a wound (a yes is a pointer):", "",
              "| Question asked | Yes | No | Not read as yes or no |",
              "|---|---|---|---|"]  # fmt: skip
    for key, question in photo.QUESTIONS.items():
        if key != photo.GATE:
            vals = [r["answers"].get(key) for r in used]
            yes, no = sum(v is True for v in vals), sum(v is False for v in vals)
            lines.append(f"| {question} | {yes} | {no} | {len(vals) - yes - no} |")
    one = [r["seconds"] for r in rows if len(r["answers"]) == 1]
    lines += ["", "| Time per photo | Seconds |", "|---|---|",
              f"| median, all photos | {median([r['seconds'] for r in rows])} |",
              f"| median, photos read as a wound ({len(photo.QUESTIONS)} questions) | "
              f"{median([r['seconds'] for r in used])} |",
              f"| median, photos asked one question (not a wound or unclear) | {median(one)} |",
              f"| slowest | {max(r['seconds'] for r in rows):.1f} |", "",
              "No photo has a reference answer for the individual questions (redness, pus and so "
              "on), so the answer counts are counts, not accuracy. A question answered yes on "
              "every photo does not tell the photos apart.", ""]  # fmt: skip
    write_block(PHOTOS, lines, "Injury check photo pointers")


if __name__ == "__main__":
    rules_table()
    if "--photos" in sys.argv:
        photo_table(run_photos(photo_folder(), load_settings().app))
    elif "--photos-saved" in sys.argv:
        photo_table(saved_photos(photo_folder()))
