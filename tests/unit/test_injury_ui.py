"""The injury page and the chat's injury reply, run headless with a fake API."""

import io
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from medassist.injury.check import check, questions
from medassist.injury.photo import PhotoResult
from medassist.nlu.messages import MESSAGES
from medassist.ui import view
from medassist.ui.client import ApiClient, UiError

ROOT = Path(__file__).resolve().parents[2]
PAGE = str(ROOT / "app" / "pages" / "injury_check.py")
APP = str(ROOT / "app" / "streamlit_app.py")


def injury_dict(message="", answers=None, photo=None):
    found = PhotoResult("used", ("redness", "swelling"), "moondream:1.8b") if photo else None
    return check(message, answers, found, region="FR", dates={}).model_dump(mode="json")


def jpeg(size=(1200, 900)):
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 120, 110)).save(buf, "JPEG")
    return buf.getvalue()


def medicine_answer(message, verdict="SERIOUS_CONCERN"):
    return {"request_id": "r2", "intent": "CHECK_COMBINATION", "verdict": verdict,
            "headline": "A serious concern was found.", "recognized_drugs": [
                {"input": "warfarin", "ingredient": "warfarin", "match": "exact"}],
            "profile_used": {}, "left_out": [], "questions": [], "notices": [],
            "incomplete_reasons": [], "flags": [], "checked": [], "not_checked": [],
            "message": message, "explanation": "", "disclaimer_id": "standard_v1"}  # fmt: skip


@pytest.fixture
def fake(monkeypatch):
    calls = {"injury": [], "check": []}
    box = {"photo_model": "moondream:1.8b", "error": None, "check": None}

    def injury_questions(self):
        if box["error"]:
            raise box["error"]
        return questions("FR") | {"photo": {"model": box["photo_model"], "max_mb": 8}}

    def injury(self, message, answers, photo=None):
        calls["injury"].append((message, answers, photo))
        return injury_dict(message, answers, photo)

    def check_(self, message, profile=None):
        calls["check"].append(message)
        if box["check"]:
            return box["check"](message)
        resp = injury_dict(message)
        return {"request_id": "r1", "intent": "INJURY", "verdict": "UNABLE_TO_ASSESS",
                "headline": "This looks like a question about a wound.", "notices": [],
                "flags": [], "injury": resp}  # fmt: skip

    monkeypatch.setattr(ApiClient, "injury_questions", injury_questions)
    monkeypatch.setattr(ApiClient, "injury", injury)
    monkeypatch.setattr(ApiClient, "check", check_)
    monkeypatch.setattr(ApiClient, "version", lambda self: {"model": None, "data_versions": {}})
    return calls, box


def shown(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [w.value for w in at.warning] + [i.value for i in at.info]
    return "\n".join(parts)


def submit(at):
    next(b for b in at.button if b.label == "Check").click().run()


def test_page_lists_every_question_with_the_emergency_numbers(fake):
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.radio) == 13 and all(r.value == "Not answered" for r in at.radio)
    text = shown(at)
    assert "15 (SAMU) or 112" in text and "3114" in text and "Not medical advice" in text
    assert "not saved or logged" in text


def test_answers_are_sent_and_the_level_is_shown(fake):
    calls, _ = fake
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    for r in at.radio:
        r.set_value("No")
    at.radio(key="sign_bite").set_value("Yes")
    submit(at)
    message, answers, photo = calls["injury"][-1]
    assert answers["bite"] == "yes" and answers["dirty"] == "no" and photo is None
    text = shown(at)
    assert "Get medical help today" in text and "you were bitten by a person" in text
    assert "Information from the NHS website" in text


def test_unanswered_questions_are_left_out_and_listed(fake):
    calls, _ = fake
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    at.radio(key="sign_bleeding").set_value("No")
    submit(at)
    assert calls["injury"][-1][1] == {"bleeding": "no"}
    assert "Could not assess" in shown(at)


def test_no_photo_field_when_photos_are_off(fake):
    _, box = fake
    box["photo_model"] = None
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    assert "Photos are turned off" in shown(at)
    assert at.chat_input(key="injury_input").placeholder == "Describe the wound, then send"


def test_message_box_sends_the_description_and_photo_with_the_answers(fake):
    calls, _ = fake
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    at.radio(key="sign_bite").set_value("No")
    box = at.chat_input(key="injury_input")
    box.set_value("a cut on my finger from a knife")
    box.upload("cut.jpg", jpeg(), "image/jpeg")
    at.run()
    assert not at.exception
    message, answers, photo = calls["injury"][-1]
    assert message == "a cut on my finger from a knife" and answers == {"bite": "no"}
    with Image.open(io.BytesIO(photo)) as im:
        assert im.format == "JPEG" and max(im.size) == 768
    text = shown(at)
    assert "Sent with your answers" in text and "a cut on my finger" in text
    assert len(at.image) == 1


def test_questions_the_photo_pointed_to_come_first_and_the_rest_stay_closed(fake):
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    at.chat_input(key="injury_input").upload("cut.jpg", jpeg(), "image/jpeg")
    at.run()
    infection = "Is the cut swollen, red and getting more painful, or is pus coming out of it?"
    assert any(m.value == "**Questions the photo pointed to**" for m in at.markdown)
    assert any(infection in m.value for m in at.main.markdown)
    rest = next(e for e in at.expander if e.label.startswith("Other questions without"))
    assert rest.label == "Other questions without an answer (12)" and not rest.proto.expanded
    assert all(infection not in m.value for m in rest.markdown)


def test_check_button_sends_the_kept_description_and_photo_again(fake):
    calls, _ = fake
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    at.chat_input(key="injury_input").upload("cut.png", jpeg(), "image/png")
    at.run()
    first = calls["injury"][-1][2]
    at.radio(key="sign_dirty").set_value("Yes")
    submit(at)
    message, answers, photo = calls["injury"][-1]
    assert photo == first and answers == {"dirty": "yes"} and message == ""
    at.button(key="injury_drop").click().run()
    submit(at)
    assert calls["injury"][-1][2] is None and "Sent with your answers" not in shown(at)


def test_a_file_that_is_not_a_photo_is_refused_before_any_check(fake):
    calls, _ = fake
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    at.chat_input(key="injury_input").upload("cut.jpg", b"not a photo", "image/jpeg")
    at.run()
    assert calls["injury"] == []
    assert any("could not be read as a photo" in e.value for e in at.error)


def chat_with_photo(text, photo):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    box = at.chat_input[0]
    if text:
        box.set_value(text)
    box.upload("wound.jpg", photo, "image/jpeg")
    at.run()
    return at


def test_chat_photo_with_a_wound_message_goes_to_the_injury_check(fake):
    calls, _ = fake
    wound = view.INJURY_EXAMPLES[0]
    at = chat_with_photo(wound, jpeg())
    assert not at.exception
    assert calls["check"] == [wound]
    message, answers, photo = calls["injury"][-1]
    assert message == wound and answers == {} and photo
    assert len(at.image) == 1 and "Get medical help today" in shown(at)


def test_chat_photo_alone_is_checked_as_a_wound(fake):
    calls, _ = fake
    at = chat_with_photo("", jpeg())
    assert calls["check"] == [] and calls["injury"][-1][0] == ""
    assert view.PHOTO_HEADLINE in shown(at)


def test_chat_photo_with_a_message_naming_no_medicine_is_checked_as_a_wound(fake):
    calls, box = fake
    box["check"] = lambda m: medicine_answer(MESSAGES["no_drug"], "UNABLE_TO_ASSESS") | {
        "recognized_drugs": []}  # fmt: skip
    chat_with_photo("is this infected?", jpeg())
    assert calls["injury"][-1][0] == "is this infected?"


def test_chat_photo_with_a_medicine_question_is_not_sent(fake):
    calls, box = fake
    box["check"] = lambda m: medicine_answer(None)
    at = chat_with_photo("Can I take warfarin with ibuprofen?", jpeg())
    assert calls["injury"] == []
    assert any(view.PHOTO_SKIPPED == i.value for i in at.info)


def test_chat_photo_with_an_emergency_message_is_not_sent(fake):
    calls, box = fake
    box["check"] = lambda m: medicine_answer("Call 15 now.", "EMERGENCY")
    at = chat_with_photo("I took too many pills", jpeg())
    assert calls["injury"] == [] and "Call 15 now." in shown(at)


def test_chat_answer_button_opens_the_page_with_the_message_and_photo(fake):
    calls, _ = fake
    at = chat_with_photo("I cut my finger", jpeg())
    next(b for b in at.button if b.label == "Answer the warning-sign questions").click().run()
    assert not at.exception
    assert at.session_state["injury_text"] == "I cut my finger"
    assert at.session_state["injury_photo"]["jpeg"] == calls["injury"][-1][2]


def test_page_shows_a_plain_error_when_the_api_is_down(fake):
    _, box = fake
    box["error"] = UiError("connection refused")
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.run()
    assert not at.exception and any("make serve" in e.value for e in at.error)


def test_chat_shows_the_injury_result_and_a_way_to_answer_more(fake):
    calls, _ = fake
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.session_state["pending"] = view.INJURY_EXAMPLES[0]
    at.run()
    assert not at.exception
    text = shown(at)
    assert "Get medical help today" in text and "a wound" in text
    assert any(b.label == "Answer the warning-sign questions" for b in at.button)
    assert calls["check"] == [view.INJURY_EXAMPLES[0]]


def test_injury_answers_drop_not_answered_and_map_labels():
    got = view.injury_answers({"a": "Yes", "b": "Not answered", "c": "Not sure", "d": "No"})
    assert got == {"a": "yes", "c": "not_sure", "d": "no"}


def test_injury_badges_are_not_green_and_never_say_safe():
    for level in ("URGENT", "SEE_CLINICIAN", "SELF_CARE"):
        b = view.badge(level)
        assert b["label"] and b["symbol"] and b["bg"] != "#e6f4ea"
        assert "safe" not in b["label"].lower()


def test_client_passes_on_the_reason_for_a_refused_request(monkeypatch):
    class Refused:
        status_code = 422

        def json(self):
            return {"detail": "the photo is larger than 8 MB"}

    monkeypatch.setattr("requests.request", lambda *a, **k: Refused())
    with pytest.raises(UiError) as err:
        ApiClient("http://127.0.0.1:9").injury("", {}, b"x")
    assert err.value.status == 422 and "8 MB" in str(err.value)
