import json

import pytest
from fastapi.testclient import TestClient

from medassist.api.app import create_app
from medassist.safety.response import CheckResponse
from tests.unit.test_nlu import parser  # noqa: F401  (fixture)


class FakePipeline:
    """Stands in for SafetyPipeline: records what it was given and returns a fixed response."""

    versions = {"kb": "test"}

    def __init__(self, normalizer):
        self.normalizer, self.calls = normalizer, []

    def answer(self, text, session=None, extra_unresolved=None):
        self.calls.append((text, session, extra_unresolved))
        return CheckResponse(
            verdict="UNABLE_TO_ASSESS", headline="h", intent="LABEL_QUESTION",
            questions=["Which one?"] if "which" in text else [],
        )  # fmt: skip


@pytest.fixture
def client(parser, tmp_path):  # noqa: F811
    fake = FakePipeline(parser.n)
    app = create_app(fake, {"mode": "deterministic", "model": None},
                     feedback_path=tmp_path / "fb.jsonl",
                     log_path=tmp_path / "log.jsonl")  # fmt: skip
    with TestClient(app) as c:
        c.fake, c.tmp = fake, tmp_path
        yield c


def test_check_returns_a_valid_response_and_request_id(client):
    r = client.post("/check", json={"message": "warfarin and ibuprofen?"},
                    headers={"x-request-id": "abc123"})  # fmt: skip
    assert r.status_code == 200
    body = CheckResponse.model_validate(r.json())
    assert body.request_id == "abc123" and r.headers["x-request-id"] == "abc123"


def test_check_log_has_no_message_text(client):
    client.post("/check", json={"message": "my secret text about warfarin"})
    log = (client.tmp / "log.jsonl").read_text()
    assert "secret" not in log and json.loads(log.splitlines()[0])["verdict"]


def test_check_rejects_a_long_message(client):
    assert client.post("/check", json={"message": "x" * 4001}).status_code == 422


def test_check_profile_fields_reach_the_pipeline(client):
    profile = {"conditions": ["asthma"], "current_meds": ["warfarin"], "allergies": ["zzzz"]}
    client.post("/check", json={"message": "x", "profile": profile})
    _, session, extra = client.fake.calls[-1]
    p = session.profile
    assert [c.name for c in p.conditions] == ["Asthma"]
    assert [m.set_key for m in p.current_meds] == ["warfarin"]
    assert extra and extra[0].input == "zzzz"


def test_ask_keeps_the_session_between_calls(client):
    a = client.post("/ask", json={"message": "first"}).json()
    b = client.post("/ask", json={"message": "second", "session_id": a["session_id"]}).json()
    assert a["session_id"] == b["session_id"]
    assert client.fake.calls[0][1] is client.fake.calls[1][1]


def test_ask_flags_clarification(client):
    r = client.post("/ask", json={"message": "which one"}).json()
    assert r["needs_clarification"] and r["questions"] == ["Which one?"]


def test_feedback_is_stored_with_redaction(client):
    r = client.post("/feedback", json={"request_id": "r1", "rating": "up",
                                       "comment": "mail me at a.b@example.com"})  # fmt: skip
    assert r.json() == {"status": "stored"}
    line = (client.tmp / "fb.jsonl").read_text()
    assert "example.com" not in line and "r1" in line


def test_feedback_rejects_a_bad_rating(client):
    assert client.post("/feedback", json={"request_id": "r", "rating": "meh"}).status_code == 422


def test_health_and_version(client):
    assert client.get("/health").json()["pipeline_loaded"] is True
    v = client.get("/version").json()
    assert v["mode"] == "deterministic" and v["data_versions"] == {"kb": "test"}


def test_check_profile_organ_status_is_passed_on(client):
    client.post("/check", json={"message": "x", "profile": {"renal_status": "impaired"}})
    _, session, _ = client.fake.calls[-1]
    assert session.profile.renal_status == "impaired" and session.profile.hepatic_status is None
