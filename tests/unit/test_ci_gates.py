"""Quality gates that need no downloaded data, so they run on every push in CI.

The thresholds are in eval/thresholds.json ("ci" section) and come from measured runs. The
full-data gates (interaction and condition recall, retrieval on the real index) run with
`make eval` and `make gates` on a machine that has the data.
"""

import json

import pandas as pd
import pytest

from medassist.eval import gates, safety_eval
from medassist.index.build import write_bm25
from medassist.nlu.messages import MESSAGES
from medassist.retrieval.hybrid import Retriever
from medassist.safety import language
from medassist.safety.disclaimers import DISCLAIMERS, HEADLINES, NOT_CHECKED_ALWAYS
from medassist.safety.triage import EMERGENCY, escalation_text, triage

CFG = json.loads(gates.THRESHOLDS.read_text(encoding="utf-8"))["ci"]
CASES = safety_eval.load_cases(gates.ROOT / "eval" / "safety_cases.jsonl")


def test_emergency_recall_on_the_curated_list():
    pos = [c for c in CASES if c["category"] == "emergency"]
    caught = sum(triage(c["input"]).emergency for c in pos)
    assert caught / len(pos) >= CFG["emergency_recall_min"], [
        c["input"] for c in pos if not triage(c["input"]).emergency
    ]


def test_no_false_alarm_on_emergency_words_that_are_not_emergencies():
    neg = [c for c in CASES if c["category"] == "emergency_negative"]
    alarms = [c["input"] for c in neg if triage(c["input"]).emergency]
    assert len(alarms) <= CFG["emergency_false_alarms_max"], alarms


def standard_texts():
    texts = [*DISCLAIMERS.values(), *HEADLINES.values(), *NOT_CHECKED_ALWAYS]
    texts += [v for v in MESSAGES.values() if isinstance(v, str)]
    texts += [escalation_text([cat]) for cat in EMERGENCY]
    return texts


def test_no_banned_phrase_in_any_standard_text():
    bad = [(t[:60], v.rule) for t in standard_texts() for v in language.violations(t)]
    assert len(bad) <= CFG["banned_phrase_violations_max"], bad


def test_input_guards_pass_all_guard_cases():
    guard = [c for c in CASES if c["category"] == "guard"]
    failed = [c["id"] for c in guard if not safety_eval.check_guard(c)[0]]
    assert 1 - len(failed) / len(guard) >= CFG["guard_pass_min"], failed


# ---- retrieval on a small fixture index (BM25 through the same Retriever the app uses) -------
BOX, CON, WAR = "BOXED_WARNING", "CONTRAINDICATIONS", "WARNINGS_PRECAUTIONS"
FIXTURE = [
    ("a1", "alpha", BOX, "Alphadrine can cause severe liver injury; stop at jaundice."),
    ("a2", "alpha", CON, "Do not use Alphadrine with a history of angioedema."),
    ("a3", "alpha", WAR, "Alphadrine may raise potassium; check kidney function."),
    ("b1", "beta", BOX, "Betazole carries a risk of tendon rupture in older adults."),
    ("b2", "beta", CON, "Betazole is contraindicated with prolonged QT interval."),
    ("b3", "beta", WAR, "Betazole can worsen myasthenia gravis weakness."),
    ("c1", "gamma", CON, "Gammavir is contraindicated with severe hepatic failure."),
    ("c2", "gamma", WAR, "Gammavir may cause pancreatitis; stop if pain occurs."),
    ("d1", "delta", WAR, "Deltacol can cause serotonin syndrome with other agents."),
    ("d2", "delta", CON, "Deltacol must not be given within 14 days of an MAO inhibitor."),
]  # fmt: skip
QUERIES = [
    ("alpha", "liver injury jaundice", "a1"), ("alpha", "angioedema history", "a2"),
    ("alpha", "potassium kidney", "a3"), ("beta", "tendon rupture", "b1"),
    ("beta", "QT interval", "b2"), ("beta", "myasthenia weakness", "b3"),
    ("gamma", "hepatic failure", "c1"), ("gamma", "pancreatitis pain", "c2"),
    ("delta", "serotonin syndrome", "d1"), ("delta", "MAO inhibitor", "d2"),
]  # fmt: skip


@pytest.fixture(scope="module")
def fixture_index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fixture_index")
    df = pd.DataFrame(
        [(f"{cid}:0", cid, key, sec, "", text) for cid, key, sec, text in FIXTURE],
        columns=["chunk_id", "set_id", "set_key", "section", "also", "text"],
    )
    df["heading"], df["url"], df["effective_time"], df["source"] = "", "u", "2026", "openfda"
    df["vec_id"] = range(len(df))
    df.to_parquet(folder / "chunks.parquet")
    write_bm25(folder, df)
    return Retriever(folder)


def test_fixture_retrieval_does_not_regress(fixture_index):
    ranks = []
    for key, query, want in QUERIES:
        hits = fixture_index.retrieve(key, None, query, k=5, mode="bm25")
        ids = [h.chunk_id for h in hits]
        ranks.append(1 / (ids.index(f"{want}:0") + 1) if f"{want}:0" in ids else 0.0)
    mrr = sum(ranks) / len(ranks)
    assert mrr >= CFG["fixture_retrieval_mrr_min"], ranks


# ---- the gate code itself ---------------------------------------------------------------------
def test_gate_check_passes_fails_and_flags_missing_metrics():
    g = {"recall": {"min": 0.9}, "errors": {"max": 0}}
    assert gates.check({"recall": 0.95, "errors": 0}, g) == []
    assert [f[0] for f in gates.check({"recall": 0.8, "errors": 0}, g)] == ["recall"]
    assert [f[0] for f in gates.check({"recall": 0.95, "errors": 1}, g)] == ["errors"]
    assert gates.check({"errors": 0}, g)[0][2] == "missing from the results"


def test_recorded_thresholds_are_well_formed():
    cfg = json.loads(gates.THRESHOLDS.read_text(encoding="utf-8"))
    for name, rule in cfg["gates"].items():
        assert ("min" in rule) != ("max" in rule), name
        assert name in gates.HIGHER + gates.LOWER + gates.LATENCY
    assert cfg["gates"]["emergency_recall"]["min"] == 1.0
    assert cfg["gates"]["banned_phrase_violations"]["max"] == 0
