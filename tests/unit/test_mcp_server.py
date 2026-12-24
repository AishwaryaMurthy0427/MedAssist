import asyncio
import json

import pytest

pytest.importorskip("mcp")

from mcp.client import Client  # noqa: E402

from medassist.mcp_server import INSTRUCTIONS, build_server  # noqa: E402
from tests.unit.test_api import FakePipeline  # noqa: E402
from tests.unit.test_nlu import parser  # noqa: E402, F401  (fixture)


def call(server, name, arguments):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, arguments)

    return asyncio.run(go())


def data(result):
    return json.loads(result.content[0].text)


def tools(server):
    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools

    return asyncio.run(go())


def test_four_read_only_tools_are_listed(parser):  # noqa: F811
    listed = {t.name: t for t in tools(build_server(FakePipeline(parser.n)))}
    assert set(listed) == {"check_medications", "look_up_drug", "reported_events", "check_wound"}
    for t in listed.values():
        assert t.annotations.read_only_hint is True and t.annotations.open_world_hint is False


def test_check_returns_a_verdict_without_the_trace(parser):  # noqa: F811
    fake = FakePipeline(parser.n)
    r = call(build_server(fake), "check_medications", {"message": "warfarin and ibuprofen?"})
    assert not r.is_error
    body = data(r)
    assert body["verdict"] == "UNABLE_TO_ASSESS" and "trace" not in body
    assert fake.calls[0][0] == "warfarin and ibuprofen?"


def test_profile_names_are_resolved_like_the_api(parser):  # noqa: F811
    fake = FakePipeline(parser.n)
    call(build_server(fake), "check_medications",
         {"message": "can I take ibuprofen?", "profile": {"conditions": ["asthma"]}})  # fmt: skip
    session = fake.calls[0][1]
    assert any(c.name for c in session.profile.conditions)


def test_a_message_over_the_limit_is_refused(parser):  # noqa: F811
    r = call(build_server(FakePipeline(parser.n)), "check_medications", {"message": "x" * 4001})
    assert r.is_error


def test_unresolved_name_is_reported_as_a_question(parser):  # noqa: F811
    server = build_server(FakePipeline(parser.n))
    out = data(call(server, "look_up_drug", {"name": "zzzzqqqq"}))
    assert out["status"] == "unresolved" and out["question"]


def test_reported_events_say_when_the_table_is_missing(parser):  # noqa: F811
    fake = FakePipeline(parser.n)
    fake.signals = None
    out = data(call(build_server(fake), "reported_events", {"ingredient": "warfarin"}))
    assert out["status"] == "unavailable"


def test_instructions_never_call_anything_safe():
    assert "never says a combination is safe" in INSTRUCTIONS


def test_check_wound_returns_a_level_and_refuses_unknown_signs(parser):  # noqa: F811
    server = build_server(FakePipeline(parser.n))
    out = data(call(server, "check_wound", {"message": "I grazed my knee",
                                            "answers": {"bite": "yes"}}))  # fmt: skip
    assert out["level"] == "URGENT" and out["crisis_line"] and "bite" in out["reasons"]
    bad = data(call(server, "check_wound", {"answers": {"healing_well": "yes"}}))
    assert bad["status"] == "invalid"
