"""The injury page and the chat's injury reply, run headless with a fake API."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from medassist.injury.check import check, questions
from medassist.ui import view
from medassist.ui.client import ApiClient, UiError

ROOT = Path(__file__).resolve().parents[2]
PAGE = str(ROOT / "app" / "pages" / "injury_check.py")
APP = str(ROOT / "app" / "streamlit_app.py")


def injury_dict(message="", answers=None):
    return check(message, answers, region="FR", dates={}).model_dump(mode="json")


@pytest.fixture
def fake(monkeypatch):
    calls = {"injury": [], "check": []}
    box = {"photo_model": "moondream:1.8b", "error": None}

    def injury_questions(self):
        if box["error"]:
            raise box["error"]
        return questions("FR") | {"photo": {"model": box["photo_model"], "max_mb": 8}}

    def injury(self, message, answers, photo=None):
        calls["injury"].append((message, answers, photo))
        return injury_dict(message, answers)

    def check_(self, message, profile=None):
        calls["check"].append(message)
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
    assert any(b.label == "Answer the questions or add a photo" for b in at.button)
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
