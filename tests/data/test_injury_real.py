"""The injury check against the saved NHS and MedlinePlus pages and the real pipeline."""

import json

import pytest

from medassist.injury import rules
from medassist.injury.check import check

FOLDER = rules.newest_snapshot()
pytestmark = pytest.mark.skipif(FOLDER is None, reason="injury pages not saved (make injury-pages)")


def test_every_quote_is_word_for_word_on_the_saved_pages():
    assert rules.missing_quotes(rules.load(), FOLDER) == []


def test_answers_take_the_dates_of_the_newest_saved_copy():
    files = json.loads((FOLDER / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    dates = rules.source_dates()
    for key, src in rules.load().sources.items():
        info = files[src["file"]]
        assert info["source_updated"]
        assert dates[key] == {
            "copied": info["retrieved_at"][:10],
            "reviewed": info["source_updated"],
        }


def test_dates_recorded_in_the_table_belong_to_a_saved_copy_with_every_quote():
    table = rules.load()
    for key, src in table.sources.items():
        folder = rules.SNAPSHOTS / src["copied"]
        assert folder in rules.snapshots(), f"no saved copy from {src['copied']}"
        files = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
        assert files[src["file"]]["source_updated"] == src["reviewed"]
        assert [t for s, t in rules.missing_quotes(table, folder) if s == key] == []


def test_answers_carry_the_nhs_as_at_date():
    resp = check("", {})
    nhs = next(s for s in resp.sources if "NHS" in s.name)
    copied = rules.source_dates()["nhs"]["copied"]
    assert nhs.attribution.endswith(rules.as_at(copied))
    assert all(
        q.copied == copied for s in resp.signs for q in s.quotes if q.source == "NHS website"
    )


@pytest.fixture(scope="module")
def pipe():
    from medassist.kb.ingredients import KB_DIR

    if not (KB_DIR / "aliases.parquet").exists():
        pytest.skip("knowledge base not built")
    from medassist.safety.pipeline import SafetyPipeline

    return SafetyPipeline.load()


def test_a_wound_message_goes_to_the_injury_check(pipe):
    resp = pipe.answer("I grazed my knee on the pavement and there is soil in it")
    assert resp.intent == "INJURY" and resp.injury.level == "URGENT"
    assert "dirty" in resp.injury.reasons


def test_a_medicine_question_with_a_wound_keeps_the_medicine_check(pipe):
    resp = pipe.answer("I cut my finger. Can I take ibuprofen with warfarin?")
    assert resp.intent != "INJURY" and resp.injury is None and resp.flags
    assert any("mentions a wound" in n for n in resp.notices)


def test_cutting_a_tablet_is_not_a_wound(pipe):
    resp = pipe.answer("Can I cut my metformin tablet in half?")
    assert resp.intent != "INJURY" and resp.injury is None
