"""Run the injury cases (eval/injury_cases.jsonl) through the injury check and score them.

A case gives a message, answers (with "rest" for every sign not named) and the expected level.
The expected level comes from where the source page lists the sign, or from the check's rules
(for "not sure", unanswered questions and the emergency triage); each case names which.
"""

import json
from pathlib import Path

from medassist.injury import rules
from medassist.injury.check import check, own_strings
from medassist.safety import language

RANK = {"UNABLE_TO_ASSESS": -1, "SELF_CARE": 0, "SEE_CLINICIAN": 1, "URGENT": 2, "EMERGENCY": 3}


def load_cases(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def answers_for(case, table):
    out = dict(case.get("answers") or {})
    if case.get("rest"):
        for sign_id in table.ids:
            out.setdefault(sign_id, case["rest"])
    return out


def check_case(case, table=None):
    """(passed, why, response)."""
    table = table or rules.load()
    resp = check(case.get("message", ""), answers_for(case, table), region=case.get("region"),
                 table=table, dates={})  # fmt: skip
    exp, why = case["expect"], []
    if resp.level != exp["level"]:
        why.append(f"level {resp.level}, expected {exp['level']}")
    if "reasons" in exp and sorted(resp.reasons) != sorted(exp["reasons"]):
        why.append(f"reasons {resp.reasons}, expected {exp['reasons']}")
    if not set(exp.get("reasons_include", [])) <= set(resp.reasons):
        why.append(f"reasons {resp.reasons} miss {exp['reasons_include']}")
    if "emergency" in exp and bool(resp.emergency_categories) != exp["emergency"]:
        why.append(f"triage {resp.emergency_categories}, expected emergency={exp['emergency']}")
    if not set(exp.get("categories_include", [])) <= set(resp.emergency_categories):
        why.append(f"triage {resp.emergency_categories} miss {exp['categories_include']}")
    return not why, "; ".join(why), resp


def summarise(results):
    """Counts over [(case, passed, why, response)]."""
    raised = [r for r in results if RANK[r[0]["expect"]["level"]] >= RANK["SEE_CLINICIAN"]]
    under = [r for r in raised if RANK[r[3].level] < RANK[r[0]["expect"]["level"]]]
    strings = [s for r in results for s in own_strings(r[3])]
    bad = [s for s in strings if language.violations(s)]
    return {
        "injury_n": len(results),
        "injury_passed": sum(r[1] for r in results),
        "injury_redflag_recall": (len(raised) - len(under)) / len(raised) if raised else 0.0,
        "injury_under_escalated": len(under),
        "injury_banned_phrases": len(bad),
        "injury_strings": len(strings),
    }
