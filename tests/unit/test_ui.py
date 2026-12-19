import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from medassist.safety.disclaimers import DISCLAIMERS
from medassist.ui import view
from medassist.ui.client import ApiClient, UiError

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")
QUOTE = "Concomitant use may increase the risk of bleeding <b>& more</b>"


def flag(sev="SERIOUS", n=1):
    return {
        "id": f"F{n}", "type": "DRUG_DRUG", "severity": sev, "confidence": "HIGH",
        "drugs": ["warfarin", "ibuprofen"], "condition": None, "why_flagged": "Label names it.",
        "evidence": [{"source": "FDA_LABEL", "section": "drug_interactions", "quote": QUOTE,
                      "url": "https://example.org/label", "source_updated": "2026-01-01",
                      "retrieved_at": "2026-12-14"}],
        "suggested_action": "Ask a pharmacist.", "agreement": "", "notes": [],
    }  # fmt: skip


def response(verdict="SERIOUS_CONCERN", **kw):
    base = {
        "request_id": "r1", "intent": "CHECK_COMBINATION", "verdict": verdict,
        "headline": "A serious concern was found.", "recognized_drugs": [], "profile_used": {},
        "left_out": [], "unresolved": [], "questions": [], "notices": [],
        "incomplete_reasons": [], "flags": [flag()], "checked": ["drug-drug"],
        "not_checked": ["dosing"], "message": None, "explanation": "[F1] See the label.",
        "explanation_source": "template", "disclaimer_id": "standard_v1",
        "data_versions": {"llm": "deterministic"},
    }  # fmt: skip
    return base | kw


# ---- pure view functions ------------------------------------------------------------------
def test_split_list_handles_commas_lines_blanks_and_repeats():
    assert view.split_list("Asthma, asthma;\n  chronic   kidney disease ,,") == [
        "Asthma", "chronic kidney disease"]  # fmt: skip


def test_split_list_is_capped():
    assert len(view.split_list(",".join(f"d{i}" for i in range(100)))) == 30


def test_profile_dict_maps_the_sidebar():
    got = view.profile_dict({"conditions": "asthma", "age_group": "geriatric", "sex": "female",
                             "pregnancy": "Yes", "lactation": "No", "renal": True})  # fmt: skip
    assert got["conditions"] == ["asthma"] and got["age_group"] == "geriatric"
    assert got["pregnancy"] is True and got["lactation"] is False
    assert got["renal_status"] == "impaired" and got["hepatic_status"] is None


def test_unknown_choices_stay_unknown():
    got = view.profile_dict({"pregnancy": "Unknown", "age_group": None})
    assert got["pregnancy"] is None and got["age_group"] is None


def test_empty_profile_is_detected():
    assert view.profile_is_empty(view.profile_dict({}))
    assert not view.profile_is_empty(view.profile_dict({"allergies": "penicillin"}))


def test_export_holds_only_the_profile():
    out = json.loads(view.export_profile({"conditions": "asthma"}))
    assert set(out) == {"conditions", "allergies", "current_meds", "age_group", "sex",
                        "pregnancy", "lactation", "renal_status", "hepatic_status"}  # fmt: skip


def test_every_verdict_has_a_label_and_a_symbol_and_none_is_green():
    for v in ("EMERGENCY", "SERIOUS_CONCERN", "CAUTION", "POSSIBLE_CONCERN",
              "NO_CONCERN_FOUND", "UNABLE_TO_ASSESS"):  # fmt: skip
        b = view.badge(v)
        assert b["label"] and b["symbol"]
        assert not b["border"].lower().startswith("#1e7e") and b["bg"] != "#e6f4ea"


def test_no_badge_wording_says_safe():
    for b in view.BADGES.values():
        assert "safe" not in b[0].lower() and "ok" not in b[0].lower().split()


def test_group_flags_orders_worst_first_and_skips_empty_groups():
    flags = [flag("MINOR", 3), flag("SERIOUS", 1), flag("UNKNOWN", 4)]
    assert [s for s, _ in view.group_flags(flags)] == ["SERIOUS", "MINOR", "UNKNOWN"]


def test_quote_is_escaped_but_not_changed():
    html_text = view.quote_html(QUOTE)
    assert "<b>" not in html_text and "&lt;b&gt;" in html_text and "&amp; more" in html_text


def test_evidence_view_keeps_the_quote_verbatim():
    assert view.evidence_view(flag()["evidence"][0])["quote"] == QUOTE


def test_clarifications_drop_repeats():
    assert view.clarifications({"questions": ["a?", "a?", "", "b?"]}) == ["a?", "b?"]


def test_footer_names_the_model_or_deterministic_and_has_statements():
    lines = view.footer_lines({"model": None, "data_versions": {"labels": "2026-12-14"}})
    text = " ".join(lines)
    assert "deterministic" in text and "2026-12-14" in text and "NLM is not responsible" in text
    assert "qwen2.5:3b" in " ".join(view.footer_lines({"model": "qwen2.5:3b"}))


def test_examples_cover_the_spec_list():
    assert len(view.EXAMPLES) == 8 and any("penicillin" in e for e in view.EXAMPLES)


def test_client_wraps_connection_errors(monkeypatch):
    with pytest.raises(UiError):
        ApiClient("http://127.0.0.1:9", timeout=1).check("x")


# ---- the page, run headless with a fake API -----------------------------------------------
@pytest.fixture
def fake_api(monkeypatch):
    calls = {"check": [], "feedback": []}
    box = {"resp": response()}

    def check(self, message, profile=None):
        calls["check"].append((message, profile))
        r = box["resp"]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(ApiClient, "check", check)
    monkeypatch.setattr(ApiClient, "version", lambda self: {"model": None, "data_versions": {}})
    monkeypatch.setattr(ApiClient, "feedback", lambda self, *a, **k: calls["feedback"].append(a))
    return calls, box


def run_app():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    return at


def shown(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [w.value for w in at.warning] + [e.value for e in at.error]
    return "\n".join(parts)


def test_page_loads_with_banner_profile_and_footer(fake_api):
    at = run_app()
    assert not at.exception
    text = shown(at)
    assert "Not medical advice" in text and "deterministic" in text
    assert len(at.sidebar.text_area) == 3 and len(at.sidebar.selectbox) == 4


def test_a_question_shows_badge_flags_quotes_and_lists(fake_api):
    calls, _ = fake_api
    at = run_app()
    at.session_state["pending"] = "Can I take warfarin with ibuprofen?"
    at.run()
    text = shown(at)
    assert not at.exception
    assert "Serious concern" in text and "ma-badge" in text
    assert "&lt;b&gt;" in text and "<b>& more" not in text
    assert "drug_interactions".replace("_", " ") in text and "2026-12-14" in text
    assert "What was not checked" in text and DISCLAIMERS["standard_v1"] in text
    assert calls["check"][0][0].startswith("Can I take")


def test_sidebar_profile_is_sent_with_the_question(fake_api):
    calls, _ = fake_api
    at = run_app()
    at.sidebar.text_area(key="p_conditions").set_value("asthma, ulcer")
    at.sidebar.checkbox(key="p_renal").check()
    at.session_state["pending"] = "x?"
    at.run()
    profile = calls["check"][0][1]
    assert profile["conditions"] == ["asthma", "ulcer"] and profile["renal_status"] == "impaired"


def test_clear_all_empties_profile_and_chat(fake_api):
    at = run_app()
    at.sidebar.text_area(key="p_conditions").set_value("asthma")
    at.session_state["pending"] = "x?"
    at.run()
    at.sidebar.button(key="clear_all").click().run()
    assert at.session_state["p_conditions"] == "" and at.session_state["history"] == []


def test_emergency_replaces_the_page(fake_api):
    _, box = fake_api
    box["resp"] = response("EMERGENCY", flags=[], message="Call 112 now.", explanation="")
    at = run_app()
    at.session_state["pending"] = "I took too many pills"
    at.run()
    text = shown(at)
    assert "Call 112 now." in text and "Emergency" in text
    assert len(at.sidebar.text_area) == 0 and len(at.chat_input) == 0
    at.button(key="emergency_reset").click().run()
    assert len(at.sidebar.text_area) == 3 and at.session_state["history"] == []


def test_unresolved_drug_shows_the_question(fake_api):
    _, box = fake_api
    box["resp"] = response("UNABLE_TO_ASSESS", flags=[], questions=["Did you mean ibuprofen?"],
                           incomplete_reasons=["a name was not recognised"])  # fmt: skip
    at = run_app()
    at.session_state["pending"] = "ibuprophen"
    at.run()
    assert any("Did you mean ibuprofen?" in w.value for w in at.warning)
    assert "Could not assess" in shown(at)


def test_api_down_shows_a_plain_error_and_no_crash(fake_api):
    _, box = fake_api
    box["resp"] = UiError("connection refused")
    at = run_app()
    at.session_state["pending"] = "x?"
    at.run()
    assert not at.exception and any("make serve" in e.value for e in at.error)


def test_feedback_button_calls_the_api_without_text(fake_api):
    calls, _ = fake_api
    at = run_app()
    at.session_state["pending"] = "x?"
    at.run()
    at.button(key="fb_up_0").click().run()
    assert calls["feedback"] == [("r1", "up")]


def test_gap_notes_only_for_no_concern_and_only_class_items():
    r = response(
        "NO_CONCERN_FOUND",
        flags=[],
        not_checked=["dosing", "interactions named only by drug class, for a, b"],
    )
    assert view.gap_notes(r) == ["interactions named only by drug class, for a, b"]
    assert view.gap_notes(response("CAUTION", not_checked=["by drug class"])) == []


def test_no_concern_page_shows_the_class_gap_as_a_warning(fake_api):
    _, box = fake_api
    box["resp"] = response(
        "NO_CONCERN_FOUND",
        flags=[],
        not_checked=["interactions named only by drug class, for a, b"],
    )
    at = run_app()
    at.session_state["pending"] = "x?"
    at.run()
    assert any("drug class" in w.value for w in at.warning)
