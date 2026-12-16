import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "data" / "processed" / "kb"
needed = [KB / "aliases.parquet", KB / "word_df.parquet", KB / "conditions.parquet"]

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in needed), reason="KB or lexicon not built"
)

ORDINARY = [
    "What time does the pharmacy open on Sunday?",
    "My father went to the hospital last week and I want to know how to book a visit.",
    "I would like to know more about how medicine labels are written.",
    "Please tell me what a side effect is.",
    "Can you help me understand this page?",
    "I feel tired and I want some advice about sleeping better.",
    "The weather is hot today and I am drinking water.",
    "Thank you, that was clear.",
]


@pytest.fixture(scope="module")
def parser():
    from medassist.nlu.parser import rule_parser

    return rule_parser()


def keys(items):
    return [x.set_key for x in items]


def test_combination_with_brand_names_and_history(parser):
    r = parser.parse("Can I take Advil with Coumadin if I have a history of stomach ulcer?")
    assert r.intent.value == "CHECK_COMBINATION"
    assert keys(r.drugs_asked) == ["ibuprofen", "warfarin"]
    assert [c.name for c in r.profile_delta.conditions] == ["Stomach Ulcer"]


def test_med_list_with_pregnancy_and_kidney(parser):
    r = parser.parse(
        "I take warfarin, lisinopril and metformin. I have kidney disease and I am pregnant."
    )
    assert r.intent.value == "CHECK_MED_LIST"
    assert keys(r.profile_delta.current_meds) == ["warfarin", "lisinopril", "metformin"]
    assert r.profile_delta.pregnancy is True
    assert r.profile_delta.renal_status == "impaired"


def test_family_and_negated_history_are_not_the_patient(parser):
    r = parser.parse("My mother had a stomach ulcer. Can I take aspirin?")
    assert r.profile_delta.conditions == []
    assert [e.reason for e in r.excluded] == ["family"]
    r = parser.parse("I have no history of ulcers, can I take naproxen?")
    assert r.profile_delta.conditions == []


def test_misspelling_resolves_but_is_marked_fuzzy(parser):
    r = parser.parse("Can I take ibuprofn with warfarine?")
    assert keys(r.drugs_asked) == ["ibuprofen", "warfarin"]
    assert {d.match for d in r.drugs_asked} == {"fuzzy"}


def test_unknown_brand_is_reported_not_dropped(parser):
    r = parser.parse("Can I take Xyloprazole with warfarin?")
    assert [u.input.lower() for u in r.unresolved] == ["xyloprazole"]


@pytest.mark.parametrize("text", ORDINARY)
def test_ordinary_sentences_find_no_drug_or_condition(parser, text):
    r = parser.parse(text)
    assert not r.drugs_asked and not r.profile_delta.current_meds
    assert not r.profile_delta.conditions and not r.unresolved


def test_parse_latency(parser):
    texts = ["Can I take Advil with Coumadin if I have a history of stomach ulcer?"] * 50
    start = time.perf_counter()
    for t in texts:
        parser.parse(t)
    assert (time.perf_counter() - start) / len(texts) < 0.5
