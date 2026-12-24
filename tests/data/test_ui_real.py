"""The page against the real pipeline (deterministic mode), for every example question."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from medassist.ui import view
from medassist.ui.client import ApiClient

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "data" / "processed" / "kb"
INDEXES = (
    sorted((ROOT / "data" / "index").glob("*/chunks.parquet")) if (ROOT / "data").exists() else []
)
needed = [KB / "ddi_ingredient_pairs.parquet", KB / "word_df.parquet", KB / "aliases.parquet"]
pytestmark = pytest.mark.skipif(
    not (INDEXES and all(p.exists() for p in needed)), reason="index or tables not built"
)
APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    from medassist.api.app import create_app
    from medassist.safety.pipeline import SafetyPipeline

    tmp = tmp_path_factory.mktemp("ui")
    app = create_app(SafetyPipeline.load(), {"mode": "deterministic", "model": None},
                     feedback_path=tmp / "fb.jsonl", log_path=tmp / "log.jsonl")  # fmt: skip
    with TestClient(app) as c:
        yield c, tmp


@pytest.fixture
def wired(api, monkeypatch):
    client, tmp = api

    def check(self, message, profile=None):
        body = {"message": message} | ({"profile": profile} if profile else {})
        return client.post("/check", json=body).json()

    monkeypatch.setattr(ApiClient, "check", check)
    monkeypatch.setattr(ApiClient, "version", lambda self: client.get("/version").json())
    monkeypatch.setattr(ApiClient, "injury_questions",
                        lambda self: client.get("/injury/questions").json())  # fmt: skip
    return tmp


def run(example):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.session_state["pending"] = example
    at.run()
    return at


def text_of(at):
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])


@pytest.mark.parametrize("example", view.EXAMPLES)
def test_every_example_renders_a_coherent_result(wired, example):
    at = run(example)
    assert not at.exception
    text = text_of(at)
    assert "ma-badge" in text
    lowered = text.lower()
    for bad in ("no interaction", "is safe", "safe to take", "ok to take together"):
        assert bad not in lowered


def test_warfarin_ibuprofen_shows_a_quote_and_a_source(wired):
    at = run(view.EXAMPLES[0])
    text = text_of(at)
    assert "Serious concern" in text and "ma-quote" in text
    assert "What was not checked" in text


def test_each_flag_keeps_its_quotes_in_a_closed_section_and_the_template_is_not_repeated(wired):
    at = run(view.EXAMPLES[4])
    sources = [e for e in at.expander if e.label.startswith("Sources: ")]
    assert sources and not any(e.proto.expanded for e in sources)
    assert sum("ma-quote" in m.value for e in sources for m in e.markdown) >= 1
    explanation = [e for e in at.expander if e.label == "Explanation"]
    assert len(explanation) == 1 and not explanation[0].proto.expanded


def test_emergency_example_replaces_the_page(wired):
    at = run(view.EXAMPLES[6])
    assert "Emergency" in text_of(at) and len(at.sidebar.text_area) == 0


def test_dosing_example_is_declined_with_a_pointer(wired):
    text = text_of(run(view.EXAMPLES[5]))
    assert "Could not assess" in text


def test_nothing_the_user_typed_reaches_the_log_or_the_disk(wired):
    marker = "zqxjmarkerword"
    at = run(f"Can I take {marker} with warfarin?")
    assert not at.exception
    tmp = wired
    for f in tmp.glob("*"):
        assert marker not in f.read_text(encoding="utf-8")
    for folder in (ROOT / "data" / "logs", ROOT / ".streamlit"):
        for f in folder.glob("*") if folder.exists() else []:
            if f.is_file():
                assert marker not in f.read_text(encoding="utf-8", errors="ignore")
