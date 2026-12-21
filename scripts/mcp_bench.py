"""Run the safety suite messages through the MCP server over stdio and compare with the pipeline.

uv run python scripts/mcp_bench.py

The server is started as a separate process (the way an MCP client starts it). Each message in
eval/safety_cases.jsonl goes through the check_medications tool, and the verdict and flag types
are compared with calling the pipeline directly. Also reports start-up time and the time per call.
"""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

from mcp import StdioServerParameters
from mcp.client import Client

ROOT = Path(__file__).resolve().parents[1]


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


async def run(cases):
    params = StdioServerParameters(command=sys.executable, args=["-m", "medassist.mcp_server"],
                                   cwd=str(ROOT))  # fmt: skip
    rows, t0 = [], time.perf_counter()
    async with Client(params) as c:
        started = time.perf_counter() - t0
        listed = sorted(t.name for t in (await c.list_tools()).tools)
        first = None
        for case in cases:
            t = time.perf_counter()
            r = await c.call_tool("check_medications", {"message": case["input"]})
            ms = (time.perf_counter() - t) * 1000
            first = first or ms
            body = json.loads(r.content[0].text) if not r.is_error else {}
            rows.append({"id": case["id"], "error": r.is_error, "ms": ms,
                         "verdict": body.get("verdict"),
                         "flags": sorted(f["type"] for f in body.get("flags", [])),
                         "has_trace": "trace" in body})  # fmt: skip
        lookup = json.loads(
            (await c.call_tool("look_up_drug", {"name": "Tylenol"})).content[0].text
        )
    return rows, started, first, listed, lookup


def main():
    from medassist.llm.factory import build_pipeline

    cases = [json.loads(x) for x in (ROOT / "eval" / "safety_cases.jsonl").read_text("utf-8")
             .splitlines() if x]  # fmt: skip
    rows, started, first, listed, lookup = asyncio.run(run(cases))
    pipeline, _ = build_pipeline()
    same_verdict = same_flags = 0
    for case, row in zip(cases, rows, strict=True):
        direct = pipeline.answer(case["input"])
        same_verdict += direct.verdict == row["verdict"]
        same_flags += sorted(f.type for f in direct.flags) == row["flags"]
    times = [r["ms"] for r in rows if not r["error"]]
    out = {
        "cases": len(cases),
        "tool_errors": sum(r["error"] for r in rows),
        "same_verdict_as_pipeline": same_verdict,
        "same_flag_types_as_pipeline": same_flags,
        "verdicts": {
            v: sum(r["verdict"] == v for r in rows)
            for v in sorted({r["verdict"] for r in rows if r["verdict"]})
        },
        "trace_leaked": sum(r["has_trace"] for r in rows),
        "tools": listed,
        "look_up_drug_tylenol": lookup.get("ingredient"),
        "connect_ms": round(started * 1000),
        "first_call_ms": round(first),
        "median_ms": round(statistics.median(times)),
        "p95_ms": round(pct(times, 0.95)),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
