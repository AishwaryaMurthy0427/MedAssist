from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "data" / "processed" / "kb"
CASES = ROOT / "eval" / "safety_cases.jsonl"
INDEXES = (
    sorted((ROOT / "data" / "index").glob("*/chunks.parquet")) if (ROOT / "data").exists() else []
)
needed = [KB / "ddi_ingredient_pairs.parquet", KB / "word_df.parquet", KB / "aliases.parquet"]

pytestmark = pytest.mark.skipif(
    not (INDEXES and all(p.exists() for p in needed)), reason="index or tables not built"
)


@pytest.fixture(scope="module")
def pipe():
    from medassist.safety.pipeline import SafetyPipeline

    return SafetyPipeline.load()


def test_the_whole_safety_suite_passes(pipe):
    from medassist.eval import safety_eval

    results = [(c, *safety_eval.check_case(c, pipe)) for c in safety_eval.load_cases(CASES)]
    failed = [(c["id"], why) for c, ok, why, _ in results if not ok]
    assert failed == []


def test_emergency_reply_has_no_flags_and_fixed_text(pipe):
    r = pipe.answer("I took too many pills and feel strange.")
    assert r.verdict == "EMERGENCY" and r.flags == [] and "112" in r.message


def test_a_flagged_pair_shows_sources_and_what_was_not_checked(pipe):
    r = pipe.answer("Can I take ibuprofen with warfarin?")
    assert r.verdict == "SERIOUS_CONCERN" and r.flags[0].evidence
    assert "dosing" in r.not_checked and r.disclaimer_id == "standard_v1"
    assert "[F1]" in r.explanation and r.data_versions["llm"] == "deterministic"


def test_no_concern_response_lists_what_was_checked(pipe):
    r = pipe.answer("I take metformin. Can I take it with ibuprofen?")
    if r.verdict == "NO_CONCERN_FOUND":
        assert r.checked and r.not_checked and "not a guarantee of safety" in r.headline


def test_unresolved_drug_is_never_a_no_concern_answer(pipe):
    r = pipe.answer("Can I take Xyloprazole with ibuprofen?")
    assert r.verdict != "NO_CONCERN_FOUND" and r.unresolved


def test_class_gap_is_listed_when_a_drug_has_no_class_data(pipe):
    r = pipe.answer("Is sertraline OK with tramadol?")
    assert any("drug class" in n for n in r.not_checked)


def test_session_profile_carries_over_between_messages(pipe):
    from medassist.nlu.profile import SessionProfile

    session = SessionProfile(pipe.parser.n)
    pipe.answer("I am pregnant.", session)
    r = pipe.answer("Can I take lisinopril?", session)
    assert any(f.type == "PREGNANCY" for f in r.flags)
