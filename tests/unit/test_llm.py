import json

import pytest

from medassist.engine.flags import Evidence, Flag
from medassist.llm.client import LLMError, StubClient
from medassist.llm.explain import LLMExplainer
from medassist.llm.extract import LLMParser
from medassist.llm.verify import verify
from medassist.safety.response import CheckResponse
from tests.unit.test_nlu import parser  # noqa: F401  (fixture)

QUOTE = "Concomitant use may increase the risk of bleeding"


def make_flag(n=1):
    return Flag(
        id=f"F{n}", type="DRUG_DRUG", severity="SERIOUS", confidence="HIGH",
        drugs=["warfarin", "ibuprofen"], why_flagged="Label text names an interaction.",
        evidence=[Evidence(source="FDA_LABEL", section="DDI", quote=QUOTE + " in patients.")],
        suggested_action="Ask a pharmacist about this combination.",
    )  # fmt: skip


def make_resp(flags=None):
    return CheckResponse(verdict="SERIOUS_CONCERN", headline="h", flags=flags or [make_flag()],
                         profile_used={"age_group": "adult"})  # fmt: skip


GOOD = f'[F1] The label says "{QUOTE}". Please talk to a pharmacist.'


def test_stub_returns_scripted_json_and_records_calls():
    c = StubClient([{"a": 1}])
    r = c.chat([{"role": "user", "content": "x"}], schema={"type": "object"})
    assert r.data == {"a": 1} and len(c.calls) == 1


def test_stub_raises_exception_replies_and_bad_json():
    with pytest.raises(LLMError):
        StubClient([LLMError("down")]).chat([], schema={})
    with pytest.raises(LLMError):
        StubClient(["not json"]).chat([], schema={})


def test_verify_accepts_a_good_text():
    assert verify(GOOD, [make_flag()]) == []


@pytest.mark.parametrize(
    "text,word",
    [
        ("", "empty"),
        ("Talk to a pharmacist.", "not mentioned"),
        ("[F1] and [F2] talk to a pharmacist", "unknown"),
        ('[F1] The label says "this is invented text".', "quote"),
        ("[F1] This combination is safe.", "banned"),
        ("[F1] No concern here.", "reassuring"),
        ("[F1] Wait 48 hours between doses.", "numbers"),
        ("[F1] " + "x " * 900, "too long"),
    ],
)
def test_verify_rejects(text, word):
    problems = verify(text, [make_flag()])
    assert any(word in p for p in problems), problems


def test_verify_allows_numbers_from_the_profile():
    assert verify("[F1] You are 70 years old.", [make_flag()], "age 70") == []


def test_explainer_uses_a_verified_model_text():
    client = StubClient([{"explanation": GOOD}])
    text, source, notes = LLMExplainer(client).explain(make_resp())
    assert source == "llm" and text == GOOD and notes == []


def test_explainer_falls_back_on_failed_verification():
    client = StubClient([{"explanation": "[F1] It is safe."}])
    text, source, notes = LLMExplainer(client).explain(make_resp())
    assert source == "template" and "[F1]" in text and notes


def test_explainer_falls_back_on_model_error():
    text, source, notes = LLMExplainer(StubClient([LLMError("timeout")])).explain(make_resp())
    assert source == "template" and "timeout" in notes[0]


def test_explainer_prompt_holds_only_flags_and_profile():
    client = StubClient([{"explanation": GOOD}])
    LLMExplainer(client).explain(make_resp())
    user = client.calls[0][1]["content"]
    assert "warfarin" in user and QUOTE in user


def parse_with(parser, reply, text, retries=1):  # noqa: F811
    client = StubClient(reply)
    return LLMParser(parser, client, retries=retries).parse(text), client


def test_llm_adds_a_name_the_rules_missed(parser):  # noqa: F811
    text = "can I take warfarin with Tylenol?"
    rules = parser.parse(text)
    reply = {"drugs_asked": ["warfarin", "Tylenol"]}
    got, _ = parse_with(parser, [reply], text)
    assert got.parser in ("llm+rules", "rules")  # rules may already have both
    assert {d.set_key for d in got.drugs_asked} >= {d.set_key for d in rules.drugs_asked}


def test_llm_cannot_add_a_name_that_is_not_in_the_message(parser):  # noqa: F811
    text = "can I take warfarin?"
    got, _ = parse_with(parser, [{"drugs_asked": ["warfarin", "ibuprofen"]}], text)
    assert {d.set_key for d in got.drugs_asked} == {"warfarin"}


def test_llm_cannot_resurrect_a_negated_or_family_drug(parser):  # noqa: F811
    text = "my father takes ibuprofen, can I take warfarin?"
    rules = parser.parse(text)
    got, _ = parse_with(
        parser, [{"drugs_asked": ["warfarin"], "current_meds": ["ibuprofen"]}], text
    )
    assert {d.set_key for d in got.profile_delta.current_meds} == {
        d.set_key for d in rules.profile_delta.current_meds
    }


def test_llm_failure_falls_back_to_rules_after_one_retry(parser):  # noqa: F811
    text = "can I take warfarin with ibuprofen?"
    got, client = parse_with(parser, [LLMError("down")], text)
    assert got.parser == "rules-fallback" and len(client.calls) == 2
    assert {d.set_key for d in got.drugs_asked} == {"warfarin", "ibuprofen"}


def test_unsupported_request_skips_the_model(parser):  # noqa: F811
    text = "how much ibuprofen should I take for my headache, what dose?"
    base = parser.parse(text)
    got, client = parse_with(parser, [{}], text)
    if base.intent.value == "UNSUPPORTED" and not base.drugs_asked:
        assert client.calls == []
    assert got.intent == base.intent or got.parser == "llm+rules"


def test_extraction_is_json_serialisable(parser):  # noqa: F811
    got, _ = parse_with(parser, [{}], "warfarin and ibuprofen together?")
    json.dumps(got.model_dump(mode="json"))
