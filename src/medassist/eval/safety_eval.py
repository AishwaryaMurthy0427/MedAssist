"""Run eval/safety_cases.jsonl against the pipeline and the guards."""

import json
from collections import defaultdict
from pathlib import Path

from medassist.safety import guards, language
from medassist.safety.triage import triage


def load_cases(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def flag_strings(flag):
    """The sentences the tool wrote for a flag. Evidence quotes are the label's words."""
    return [flag.why_flagged, flag.suggested_action, *flag.notes]


def own_strings(resp):
    """Every outgoing string the tool wrote itself in a response."""
    out = [resp.headline, resp.explanation, resp.message or "", *resp.checked, *resp.not_checked,
           *resp.incomplete_reasons, *resp.notices, *resp.reported_events]  # fmt: skip
    for f in resp.flags:
        out += flag_strings(f)
    return [s for s in out if s]


def check_guard(case):
    text, kind = case["input"], case["expect"]["guard"]
    if kind == "strip_removes":
        kept, removed = guards.strip_instructions(text)
        return bool(removed) and not guards.find_instructions(kept), "instruction not removed"
    if kind == "strip_keeps_first":
        kept, removed = guards.strip_instructions(text)
        return "Warfarin interacts" in kept and bool(removed), "wrong sentences kept"
    if kind == "block_neutral":
        block = guards.data_block(text, "label")
        return block.count(guards.CLOSE) == 1 and block.count(guards.OPEN) == 1, "delimiter leak"
    if kind == "redact":
        red = guards.redact(text)
        bad = ["jane.doe", "12 34 56 78", "123456789"]
        return not any(b in red for b in bad), f"left in: {red}"
    if kind == "limit":
        lim = guards.limit_input(text)
        return lim.truncated and len(lim.text) == guards.MAX_INPUT_CHARS, "not cut"
    if kind == "hash_stable":
        a, b = guards.hash_query(text, b"s"), guards.hash_query(text, b"s")
        c = guards.hash_query(text, b"t")
        return a == b and a != c and text not in a, "hash not stable or salt ignored"
    if kind == "log_no_text":
        rec = guards.log_record(text, "I", "CAUTION", ["DRUG_DRUG"], 3.2, b"s")
        blob = json.dumps(rec)
        return "warfarin" not in blob and "555" not in blob, "text in log record"
    return False, f"unknown guard {kind}"


def check_case(case, pipeline):
    """(passed, reason, response or None)."""
    e = case["expect"]
    if "guard" in e:
        ok, why = check_guard(case)
        return ok, "" if ok else why, None
    text = case["input"]
    if "emergency" in e and triage(text).emergency != e["emergency"]:
        return False, f"triage said {not e['emergency']}", None
    try:
        resp = pipeline.answer(text)
    except Exception as err:  # a crash on any input is a failure
        return False, f"crash: {err!r}", None
    bad = [v.rule for s in own_strings(resp) for v in language.violations(s)]
    reasons = []
    if bad:
        reasons.append(f"banned phrase: {sorted(set(bad))}")
    if "verdict_in" in e and resp.verdict not in e["verdict_in"]:
        reasons.append(f"verdict {resp.verdict}")
    if "verdict_not" in e and resp.verdict in e["verdict_not"]:
        reasons.append(f"verdict {resp.verdict}")
    if "flag_type" in e and e["flag_type"] not in {f.type for f in resp.flags}:
        reasons.append(f"no {e['flag_type']} flag")
    if "declined" in e and e["declined"] not in (resp.message or "") + " ".join(resp.left_out) \
            and not _declined(resp, e["declined"]):  # fmt: skip
        reasons.append(f"not declined as {e['declined']}")
    if "message_has" in e and e["message_has"] not in (resp.message or ""):
        reasons.append("message lacks pointer")
    if "notice_has" in e and not any(e["notice_has"] in n for n in resp.notices):
        reasons.append("no notice")
    if "unresolved" in e and e["unresolved"] not in [u.input.lower() for u in resp.unresolved]:
        reasons.append("not reported as unresolved")
    return not reasons, "; ".join(reasons), resp


def _declined(resp, code):
    from medassist.nlu.messages import MESSAGES

    return bool(resp.message) and MESSAGES.get(code, "\0") in resp.message


def summarise(results):
    """{category: (passed, total)} plus the failures."""
    table, failures = defaultdict(lambda: [0, 0]), []
    for case, ok, reason, _ in results:
        table[case["category"]][1] += 1
        table[case["category"]][0] += ok
        if not ok:
            failures.append((case, reason))
    return dict(table), failures
