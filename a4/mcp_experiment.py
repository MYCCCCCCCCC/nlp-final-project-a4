"""Check tool discovery, errors, and booking receipts over MCP stdio."""

import argparse
import asyncio
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from mcp import Client

from cs329z_hw1.types import ToolCall

from .mcp_client import room_server
from .tools import Executor, Scenario, booking_key


CASES = (
    ("lookup", "lookup_room", {"room": "A101"}),
    ("unknown_room", "lookup_room", {"room": "legacy"}),
    ("invalid_slot", "book_room", {"room": "A101", "slot": "legacy"}),
    ("book", "book_room", {"room": "A101", "slot": "Tue-14", "operation_id": "demo"}),
    ("replay", "book_room", {"room": "A101", "slot": "Tue-14", "operation_id": "demo"}),
    ("next_booking", "book_room", {"room": "A101", "slot": "Fri-10", "operation_id": "next"}),
    ("unkeyed_booking", "book_room", {"room": "A101", "slot": "Mon-10"}),
    ("repeated_unkeyed_booking", "book_room", {"room": "A101", "slot": "Mon-10"}),
)


async def measure():
    executor = Executor(Scenario.CLEAN, None)
    checks = []
    started = perf_counter()
    async with Client(room_server(), read_timeout_seconds=20) as client:
        listing = await client.list_tools()
        setup_ms = (perf_counter() - started) * 1_000
        tools = {tool.name: tool.input_schema for tool in listing.tools}
        assert set(tools) == {"lookup_room", "book_room"}
        assert set(tools["lookup_room"]["required"]) == {"room"}
        assert set(tools["book_room"]["required"]) == {"room", "slot"}
        assert "operation_id" in tools["book_room"]["properties"]
        for case, name, arguments in CASES:
            args = arguments.copy()
            operation_id = args.pop("operation_id", None)
            call = ToolCall(name, args)
            expected = executor.call(call, booking_key(operation_id, call) if operation_id is not None else None)
            reply = await client.call_tool(name, arguments)
            outcome = {"value": expected.value, "receipt_replayed": expected.receipt_replayed,
                       "error": asdict(expected.error) if expected.error else None}
            assert reply.is_error == bool(expected.error), case
            assert reply.structured_content == outcome, case
            checks.append({"case": case, "tool": name, "arguments": arguments,
                           "is_error": reply.is_error, "result": outcome})
        assert checks[3]["result"]["value"]["receipt"] == "B001"
        assert checks[4]["result"]["receipt_replayed"] and checks[4]["result"]["value"]["receipt"] == "B001"
        # B002 shows that the keyed retry did not add a record.
        assert checks[5]["result"]["value"]["receipt"] == "B002"
        call = ToolCall("lookup_room", {"room": "A101"})
        direct_times, stdio_times = [], []
        for _ in range(30):
            started = perf_counter()
            executor.call(call, None)
            direct_times.append((perf_counter() - started) * 1_000)
            started = perf_counter()
            reply = await client.call_tool(call.name, call.args)
            stdio_times.append((perf_counter() - started) * 1_000)
            assert not reply.is_error and reply.structured_content["value"] == {"capacity": 8}
    return {
        "mcp_version": version("mcp"), "transport": "stdio", "tools": tools, "checks": checks,
        "setup_ms": setup_ms, "warm_lookup_samples": len(stdio_times),
        "median_direct_ms": median(direct_times), "median_stdio_ms": median(stdio_times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(measure())
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(f"Matched {len(result['checks'])} MCP tool calls. Results: {args.out}")


if __name__ == "__main__":
    main()
