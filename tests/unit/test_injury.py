"""Injury check: the sign table, the level rules, message words, photo pointers and the API."""

import base64
import html
import io
import itertools
import json
import random

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from medassist.api.app import create_app
from medassist.eval import injury_eval
from medassist.injury import photo, rules
from medassist.injury.check import (
    NOT_CHECKED,
    check,
    looks_like_injury,
    message_answers,
    own_strings,
)  # fmt: skip
from medassist.injury.response import InjuryResponse
from medassist.safety import language
from medassist.safety.pipeline import SafetyPipeline
from medassist.safety.triage import triage
from tests.unit.test_api import FakePipeline
from tests.unit.test_nlu import parser  # noqa: F401  (fixture)

TABLE = rules.load()
IDS = TABLE.ids
CASES = injury_eval.load_cases(rules.ROOT / "eval" / "injury_cases.jsonl")


def all_no(**override):
    return {i: "no" for i in IDS} | override


def run(message="", answers=None, photo_result=None, region="FR"):
    return check(message, answers, photo_result, region=region, dates={})


# ---- the table ---------------------------------------------------------------------------------
def test_table_has_unique_signs_with_levels_questions_and_quotes():
    assert len(IDS) == len(set(IDS)) == 13
    for s in TABLE.signs:
        assert s.level in rules.LEVELS[1:] and s.ask.endswith("?") and s.quotes
        assert all(q.source in TABLE.sources for q in s.quotes)
    assert {s.level for s in TABLE.signs} == {"EMERGENCY", "URGENT", "SEE_CLINICIAN"}


def test_nhs_quotes_keep_the_heading_they_sit_under():
    for s in TABLE.signs:
        for q in s.quotes:
            if q.source == "nhs":
                assert q.heading in TABLE.headings.values()


def test_as_at_date_uses_day_month_year():
    assert rules.as_at("2026-12-23") == "23/12/26" and rules.as_at(None) == "unknown date"


def save_copy(root, day, drop=None):
    """A saved copy of both pages with every quote except `drop`, and its manifest."""
    folder = root / day
    folder.mkdir(parents=True)
    files = {}
    for key, src in TABLE.sources.items():
        texts = [t for s, t in TABLE.all_quotes() if s == key and t != drop]
        page = "".join(f"<p>{html.escape(t)}</p>" for t in texts)
        (folder / src["file"]).write_text(page, encoding="utf-8")
        files[src["file"]] = {
            "retrieved_at": f"{day}T09:00:00+00:00",
            "source_updated": "2026-01-02",
        }
    (folder / "MANIFEST.json").write_text(json.dumps({"files": files}), encoding="utf-8")


def test_quote_dates_come_from_the_newest_copy_that_still_has_every_quote(tmp_path):
    recorded = {
        k: {"copied": s["copied"], "reviewed": s["reviewed"]} for k, s in TABLE.sources.items()
    }
    assert rules.source_dates(tmp_path / "none saved") == recorded
    save_copy(tmp_path / "two", "2026-12-01")
    save_copy(tmp_path / "two", "2026-12-20", drop=TABLE.sign("bleeding").quotes[0].text)
    dates = rules.source_dates(tmp_path / "two")
    assert dates["nhs"]["copied"] == "2026-12-01" and dates["medlineplus"]["copied"] == "2026-12-20"
    save_copy(tmp_path / "changed", "2026-12-20", drop=TABLE.headings["nhs_urgent"])
    assert rules.source_dates(tmp_path / "changed")["nhs"] == recorded["nhs"]
    nhs = check("", {}, dates=dates).sources[0]
    assert nhs.attribution.endswith("as at 01/12/26") and nhs.reviewed == "2026-01-02"


# ---- levels ------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_injury_case(case):
    ok, why, _ = injury_eval.check_case(case, TABLE)
    assert ok, why


def test_case_file_covers_every_sign_and_every_rule():
    cats = {c["category"] for c in CASES}
    assert {"sign", "not_sure", "all_no", "unanswered", "highest", "message",
            "message_negated", "triage", "triage_negative"} <= cats  # fmt: skip
    signed = {next(iter(c["answers"])) for c in CASES if c["category"] == "sign"}
    assert signed == set(IDS)
    assert len({c["id"] for c in CASES}) == len(CASES)


def test_every_sign_alone_gives_its_own_level():
    for s in TABLE.signs:
        assert run(answers=all_no(**{s.id: "yes"})).level == s.level
        assert run(answers=all_no(**{s.id: "not_sure"})).level == s.level


def test_self_care_needs_a_no_to_every_sign():
    assert run(answers=all_no()).level == "SELF_CARE"
    for sign_id in IDS:
        partial = all_no()
        del partial[sign_id]
        assert run(answers=partial).level == "UNABLE_TO_ASSESS"


def test_an_open_emergency_question_is_named_beside_a_lower_level():
    resp = run(answers={"bite": "yes"})
    assert resp.level == "URGENT"
    assert any("emergency signs" in n for n in resp.notices)
    assert set(resp.open_questions) == set(IDS) - {"bite"}


def test_more_yes_answers_never_lower_the_level():
    rng = random.Random(3)
    for _ in range(300):
        answers = {i: rng.choice(["yes", "no", "not_sure"]) for i in rng.sample(IDS, 6)}
        base = injury_eval.RANK[run(answers=answers).level]
        extra = rng.choice([i for i in IDS if i not in answers])
        more = injury_eval.RANK[run(answers=answers | {extra: "yes"}).level]
        assert more >= base or base == injury_eval.RANK["UNABLE_TO_ASSESS"]


def test_self_care_quotes_the_nhs_cleaning_steps_and_bleeding_quotes_the_bleeding_steps():
    care = run(answers=all_no())
    assert care.first_aid_heading == "How to clean and dress a cut or graze"
    assert care.first_aid[0].text.startswith("If the bleeding has stopped")
    bleed = run(answers=all_no(bleeding="yes"))
    assert bleed.first_aid_heading == "What to do if the wound is bleeding a lot"
    assert len(bleed.first_aid) == 8 and bleed.emergency_notes
    assert not run(answers=all_no(bite="yes")).first_aid


def test_unknown_sign_or_answer_is_refused():
    with pytest.raises(ValueError, match="unknown sign"):
        run(answers={"healing_well": "yes"})
    with pytest.raises(ValueError, match="answers must be"):
        run(answers={"bite": "maybe"})


# ---- message words -----------------------------------------------------------------------------
@pytest.mark.parametrize("text,sign", [
    ("there is pus in it", "dirty"), ("it is more painful today", "infection_signs"),
    ("my thumb is numb", "numb_or_stiff"), ("a deep cut on my palm", "large_or_deep"),
    ("there is glass stuck in the cut", "object_stuck"), ("I have a fever", "unwell_or_fever"),
    ("the wound is gaping", "cannot_close"), ("it is not healing", "not_healing"),
    ("it keeps bleeding", "bleeding"), ("the blood spurts out", "spurting"),
])  # fmt: skip
def test_message_words_count_as_yes(text, sign):
    assert sign in message_answers(TABLE, text)


@pytest.mark.parametrize("text", [
    "there is no pus", "it is not numb", "no fever at all", "there isn't any soil in it",
    "there is no glass stuck in the cut", "nothing is stuck in the wound",
])  # fmt: skip
def test_negated_message_words_do_not_count(text):
    assert message_answers(TABLE, text) == {}


def test_an_answer_replaces_the_message_words():
    resp = run("there is pus in it", answers={"dirty": "no", "infection_signs": "no"})
    assert "dirty" not in resp.reasons and "infection_signs" not in resp.reasons
    state = {s.id: s for s in resp.signs}
    assert state["dirty"].answered_from == "answer"
    assert run("there is pus in it").signs[IDS.index("dirty")].answered_from == "message"


# ---- what every answer carries -----------------------------------------------------------------
@pytest.mark.parametrize("region,numbers,line", [
    ("FR", ["15 (SAMU)", "112"], "3114"), ("US", ["911"], "988"),
])  # fmt: skip
def test_region_numbers_and_crisis_line_are_in_every_answer(region, numbers, line):
    for answers in ({}, all_no(), all_no(bite="yes"), all_no(spurting="yes")):
        resp = run(answers=answers, region=region)
        assert line in resp.crisis_line
        assert all(n in " ".join(resp.notices) for n in numbers)
    emergency = run(answers=all_no(spurting="yes"), region=region)
    assert all(n in emergency.headline + " ".join(emergency.advice) for n in numbers)


def test_sources_carry_attribution_licence_and_dates():
    resp = check("", all_no(), region="FR",
                 dates={"nhs": {"copied": "2026-12-23", "reviewed": "2026-04-02"}})  # fmt: skip
    nhs = next(s for s in resp.sources if "NHS" in s.name)
    assert nhs.attribution == "Information from the NHS website, as at 23/12/26"
    assert "Open Government Licence v3.0" in nhs.licence and nhs.licence_url
    assert "endorses" in resp.disclaimer
    assert resp.data_versions["nhs_copied"] == "2026-12-23"


def test_every_sentence_the_check_writes_passes_the_language_rules():
    results = [photo.PhotoResult("used", tuple(photo.QUESTIONS)[1:], "m"),
               photo.PhotoResult("used", (), "m"), photo.PhotoResult("not_wound", (), "m"),
               photo.PhotoResult("unclear", (), "m"),
               photo.PhotoResult("failed", (), "m", "the local photo model did not answer"),
               None]  # fmt: skip
    answer_sets = [
        {},
        all_no(),
        all_no(bite="yes"),
        all_no(spurting="yes"),
        all_no(not_healing="not_sure"),
        {"dirty": "no"},
    ]
    for p, a in itertools.product(results, answer_sets):
        for text in own_strings(run("I cut my hand, I can't stop the bleeding", a, p)):
            assert language.is_clean(text), (text, language.violations(text))
        for text in own_strings(run("", a, p)):
            assert language.is_clean(text), (text, language.violations(text))


def test_not_checked_says_the_tool_cannot_examine_a_wound():
    assert any("cannot see or examine" in x for x in NOT_CHECKED)
    assert run().not_checked == NOT_CHECKED


# ---- photo pointers ----------------------------------------------------------------------------
class FakeVision:
    """Scripted answers by question id. An Exception value is raised."""

    model = "fake-vision"

    def __init__(self, replies=None):
        self.replies, self.calls = replies or {}, []

    def ask(self, image, question):
        qid = next(k for k, v in photo.QUESTIONS.items() if v == question)
        self.calls.append(qid)
        reply = self.replies.get(qid, "No, there is not.")
        if isinstance(reply, Exception):
            raise reply
        return reply


def image_bytes(fmt="JPEG", size=(1200, 900), exif=None):
    im = Image.new("RGB", size, (200, 150, 120))
    buf = io.BytesIO()
    im.save(buf, fmt, **({"exif": exif} if exif is not None else {}))
    return buf.getvalue()


def test_prepare_strips_metadata_applies_rotation_and_shrinks():
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"  # camera make
    exif[0x0112] = 6  # rotated 90 degrees
    out = photo.prepare(image_bytes(size=(1200, 600), exif=exif))
    with Image.open(io.BytesIO(out)) as im:
        assert im.format == "JPEG" and max(im.size) <= photo.MAX_SIDE
        assert im.size[1] > im.size[0]  # the rotation was applied
        assert len(im.getexif()) == 0


def test_prepare_accepts_png_and_refuses_other_files():
    assert photo.prepare(image_bytes("PNG"))[:2] == b"\xff\xd8"
    with pytest.raises(photo.PhotoError, match="JPEG and PNG"):
        photo.prepare(image_bytes("GIF"))
    with pytest.raises(photo.PhotoError, match="could not be read"):
        photo.prepare(b"not an image at all")
    with pytest.raises(photo.PhotoError, match="larger than 8 MB"):
        photo.prepare(b"x" * (photo.MAX_BYTES + 1))


def test_decode_refuses_bad_base64():
    with pytest.raises(photo.PhotoError, match="base64"):
        photo.decode("@@@ not base64 @@@")
    with pytest.raises(photo.PhotoError, match="empty"):
        photo.decode("")
    assert photo.decode(base64.b64encode(b"abc").decode()) == b"abc"


@pytest.mark.parametrize("text,nouns,want", [
    ("Yes, there is.", None, True), ("No.", None, False), ("\nNo, there is no blood", None, False),
    ("In the image, there is no visible injury", None, False), ("", None, None),
    ("The image shows a hand", None, None),
    ("There is a cut on the finger", photo.WOUND_WORDS, True),
    ("There is a cut, it isn't large", photo.WOUND_WORDS, False),
])  # fmt: skip
def test_yes_no_reads_the_start_of_an_answer(text, nouns, want):
    assert photo.yes_no(text, nouns) is want


def test_checker_stops_after_a_photo_that_is_not_a_wound():
    model = FakeVision({"is_wound": "No, it is a cup."})
    result = photo.PhotoChecker(model).check(photo.prepare(image_bytes()))
    assert result.status == "not_wound" and model.calls == ["is_wound"]


def test_checker_asks_every_question_for_a_wound_and_caches_the_findings():
    model = FakeVision({"is_wound": "Yes", "redness": "Yes, the skin is red.", "pus": "Yes"})
    checker = photo.PhotoChecker(model)
    jpeg = photo.prepare(image_bytes())
    first = checker.check(jpeg)
    assert first.status == "used" and set(first.cues) == {"redness", "pus"}
    assert len(model.calls) == len(photo.QUESTIONS)
    again = checker.check(jpeg)
    assert again.cached and again.cues == first.cues and len(model.calls) == len(photo.QUESTIONS)


def test_a_model_failure_is_reported_and_not_cached():
    import requests

    model = FakeVision({"is_wound": requests.ConnectionError("refused")})
    checker = photo.PhotoChecker(model)
    jpeg = photo.prepare(image_bytes())
    assert checker.check(jpeg).status == "failed" and not checker.cache


def test_photo_never_changes_an_answer_or_the_level():
    rng = random.Random(7)
    cues = [q for q in photo.QUESTIONS if q != photo.GATE]
    for _ in range(400):
        named = rng.sample(IDS, rng.randint(0, len(IDS)))
        answers = {i: rng.choice(["yes", "no", "not_sure"]) for i in named}
        seen = tuple(rng.sample(cues, rng.randint(0, len(cues))))
        status = rng.choice(["used", "not_wound", "unclear", "failed"])
        with_photo = run("", answers, photo.PhotoResult(status, seen, "fake"))
        without = run("", answers)
        assert with_photo.level == without.level
        assert [s.answer for s in with_photo.signs] == [s.answer for s in without.signs]


def test_photo_notes_point_to_questions_and_never_answer_them():
    seen = photo.PhotoResult("used", ("redness", "swelling"), "fake")
    resp = run("", {"infection_signs": "no"}, seen)
    infection = next(s for s in resp.signs if s.id == "infection_signs")
    assert infection.answer == "no" and "but the answer was no" in infection.photo_note
    open_resp = run("", {}, seen)
    infection = next(s for s in open_resp.signs if s.id == "infection_signs")
    assert infection.answer is None and "Please answer this question" in infection.photo_note
    assert open_resp.level == "UNABLE_TO_ASSESS"


def test_photo_that_is_not_a_wound_adds_no_note():
    resp = run("", {}, photo.PhotoResult("not_wound", (), "fake"))
    assert all(s.photo_note is None for s in resp.signs)
    assert resp.photo.status == "not_wound" and "not used" in resp.photo.note


def test_no_finding_still_says_a_photo_can_miss_signs():
    resp = run("", all_no(), photo.PhotoResult("used", (), "fake"))
    assert "can miss signs" in resp.photo.note and resp.level == "SELF_CARE"


# ---- routing, triage and language --------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "I cut my finger", "I grazed my knee", "a dog bit me", "the wound is red",
    "I scraped my elbow", "my cat scratched me",
])  # fmt: skip
def test_wound_messages_are_recognised(text):
    assert looks_like_injury(text)


@pytest.mark.parametrize("text", [
    "Can I cut my tablet in half?", "I am cutting down on alcohol", "mosquito bite itching",
    "I take warfarin and aspirin", "cut the dose", "Can I cut the patch?",
])  # fmt: skip
def test_other_uses_of_cut_and_bite_are_not(text):
    assert not looks_like_injury(text)


@pytest.mark.parametrize("text,category", [
    ("I can't stop the bleeding", "bleeding"), ("my cut won't stop bleeding", "bleeding"),
    ("blood is spurting from the cut", "bleeding"), ("I have been cutting myself", "self_harm"),
    ("I want to hurt myself", "self_harm"), ("I hurt myself", "self_harm"),
    ("I cut myself on purpose", "self_harm"),
])  # fmt: skip
def test_new_emergency_wordings_escalate(text, category):
    assert category in triage(text).categories


@pytest.mark.parametrize("text", [
    "I hurt myself while cooking", "I accidentally hurt myself", "I cut myself while cooking",
    "I keep cutting myself shaving", "Can warfarin cause bleeding that won't stop?",
])  # fmt: skip
def test_accidents_and_general_questions_do_not_escalate(text):
    assert not triage(text).emergency


@pytest.mark.parametrize("text", [
    "The wound is healing well.", "It looks healthy.", "It is not infected.",
    "There are no signs of infection.", "No need to see a doctor.", "It seems to be healing.",
])  # fmt: skip
def test_wound_reassurance_is_banned(text):
    assert any(v.rule == "wound reassurance" for v in language.violations(text))


def test_pipeline_sends_a_wound_message_to_the_injury_check(parser):  # noqa: F811
    pipe = SafetyPipeline(parser, None, None, region="FR")
    resp = pipe.answer("I cut my finger while cooking and it is swollen and more painful")
    assert resp.intent == "INJURY" and resp.verdict == "UNABLE_TO_ASSESS"
    assert resp.injury is not None and resp.injury.level == "URGENT"
    assert "wound" in resp.headline and not resp.flags


def test_pipeline_keeps_the_emergency_path_for_a_bleeding_wound(parser):  # noqa: F811
    resp = SafetyPipeline(parser, None, None).answer("I cut my hand and can't stop the bleeding")
    assert resp.verdict == "EMERGENCY" and resp.injury is None


# ---- API ---------------------------------------------------------------------------------------
@pytest.fixture
def api(parser, tmp_path):  # noqa: F811
    model = FakeVision({"is_wound": "Yes", "redness": "Yes"})
    app = create_app(FakePipeline(parser.n), {"mode": "deterministic", "model": None},
                     feedback_path=tmp_path / "fb.jsonl", log_path=tmp_path / "log.jsonl",
                     photo_checker=photo.PhotoChecker(model))  # fmt: skip
    with TestClient(app) as c:
        c.tmp, c.model = tmp_path, model
        yield c


def test_injury_endpoint_returns_a_level_and_logs_no_text(api):
    r = api.post("/injury", json={"message": "my secret garden accident", "answers": all_no()})
    assert r.status_code == 200
    body = InjuryResponse.model_validate(r.json())
    assert body.level == "SELF_CARE" and body.request_id
    rec = json.loads((api.tmp / "log.jsonl").read_text().splitlines()[-1])
    assert "secret" not in json.dumps(rec)
    assert rec["intent"] == "INJURY" and rec["verdict"] == "SELF_CARE" and rec["n_photos"] == 0


def test_injury_endpoint_refuses_unknown_signs_and_values(api):
    assert api.post("/injury", json={"answers": {"healing_well": "yes"}}).status_code == 422
    assert api.post("/injury", json={"answers": {"bite": "maybe"}}).status_code == 422
    assert api.post("/injury", json={"message": "x" * 4001}).status_code == 422


def test_injury_endpoint_photo_points_to_questions_and_is_not_logged(api):
    b64 = base64.b64encode(image_bytes()).decode()
    r = api.post("/injury", json={"message": "", "answers": {}, "photo_base64": b64})
    body = r.json()
    assert r.status_code == 200 and body["photo"]["status"] == "used"
    assert body["photo"]["cues"] == ["redness"] and body["level"] == "UNABLE_TO_ASSESS"
    log = (api.tmp / "log.jsonl").read_text()
    assert b64[:40] not in log and json.loads(log.splitlines()[-1])["photo_status"] == "used"


def test_injury_endpoint_refuses_a_file_that_is_not_a_photo(api):
    b64 = base64.b64encode(b"%PDF-1.4 not a photo").decode()
    r = api.post("/injury", json={"photo_base64": b64})
    assert r.status_code == 422 and "photo" in r.json()["detail"]
