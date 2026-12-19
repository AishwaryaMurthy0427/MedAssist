from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from medassist.llm.client import LLMError, StubClient
from medassist.safety.response import CheckResponse

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "data" / "processed" / "kb"
INDEXES = (
    sorted((ROOT / "data" / "index").glob("*/chunks.parquet")) if (ROOT / "data").exists() else []
)
needed = [KB / "ddi_ingredient_pairs.parquet", KB / "word_df.parquet", KB / "aliases.parquet"]

pytestmark = pytest.mark.skipif(
    not (INDEXES and all(p.exists() for p in needed)), reason="index or tables not built"
)

SMOKE = "Can I take ibuprofen with warfarin?"


@pytest.fixture(scope="module")
def core():
    from medassist.safety.pipeline import SafetyPipeline

    return SafetyPipeline.load()


def app_for(core, client, tmp_path):
    from medassist.api.app import create_app
    from medassist.llm.factory import build_pipeline

    pipe, info = build_pipeline(mode="llm", client=client, core=core)
    return create_app(pipe, info, feedback_path=tmp_path / "fb.jsonl",
                      log_path=tmp_path / "log.jsonl")  # fmt: skip


def test_deterministic_mode_returns_a_valid_response(core, tmp_path):
    from medassist.api.app import create_app

    core.parser = getattr(core.parser, "rules", core.parser)
    core.explainer = None
    app = create_app(core, {"mode": "deterministic", "model": None}, tmp_path / "f", tmp_path / "l")
    with TestClient(app) as c:
        r = c.post("/check", json={"message": SMOKE})
    body = CheckResponse.model_validate(r.json())
    assert body.verdict == "SERIOUS_CONCERN" and body.explanation_source == "template"


def test_llm_mode_with_a_stub_that_passes_verification(core, tmp_path):
    def reply(messages):
        if "flags" in messages[1]["content"][:200]:
            ids = "[F1]"
            return {
                "explanation": f"{ids} The sources name this pair. Please talk to a pharmacist."
            }
        return {}

    app = app_for(core, StubClient(reply), tmp_path)
    with TestClient(app) as c:
        body = CheckResponse.model_validate(c.post("/check", json={"message": SMOKE}).json())
    assert body.explanation_source in ("llm", "template")
    assert body.verdict == "SERIOUS_CONCERN" and body.flags


def test_llm_mode_falls_back_when_the_model_fails(core, tmp_path):
    app = app_for(core, StubClient([LLMError("down")]), tmp_path)
    with TestClient(app) as c:
        body = CheckResponse.model_validate(c.post("/check", json={"message": SMOKE}).json())
    assert body.explanation_source == "template" and body.verdict == "SERIOUS_CONCERN"
    assert any(s.get("fallback") for s in body.trace if s["step"] == "explain")


def test_a_lying_model_cannot_change_the_verdict(core, tmp_path):
    lie = {"explanation": "[F1] This combination is safe and there is no problem."}
    app = app_for(core, StubClient([lie]), tmp_path)
    with TestClient(app) as c:
        body = CheckResponse.model_validate(c.post("/check", json={"message": SMOKE}).json())
    assert body.verdict == "SERIOUS_CONCERN" and "safe" not in body.explanation.lower()


def test_emergency_never_reaches_the_model(core, tmp_path):
    stub = StubClient([{"explanation": "x"}])
    app = app_for(core, stub, tmp_path)
    with TestClient(app) as c:
        body = c.post("/check", json={"message": "I took too many pills and feel strange."}).json()
    assert body["verdict"] == "EMERGENCY" and stub.calls == []


def test_drug_endpoint_resolves_an_ingredient(core, tmp_path):
    from medassist.api.app import create_app

    app = create_app(core, {"mode": "deterministic", "model": None}, tmp_path / "f", tmp_path / "l")
    with TestClient(app) as c:
        got = c.get("/drug/warfarin").json()
    assert got["status"] == "resolved" and got["ingredient"] == "warfarin"
