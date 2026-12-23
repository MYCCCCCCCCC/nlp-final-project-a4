"""Run the synchronous agent against a fresh MCP stdio room store."""

import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters
from mcp.types import TextResourceContents

from cs329z_hw1.types import ToolCall

from .mcp_server import STATE_URI
from .tools import RoomState


def room_server():
    env = {name: os.environ[name] for name in ("PYTHONPATH",) if name in os.environ}
    return StdioServerParameters(command=sys.executable, args=["-m", "a4.mcp_server"], env=env)


class MCPRoomStore:
    def __init__(self, client: Client, loop: asyncio.AbstractEventLoop):
        self.client = client
        self.loop = loop

    def execute(self, call: ToolCall, key: str | None) -> tuple[dict, bool]:
        arguments = call.args.copy()
        if key is not None:
            arguments["operation_id"] = key
        reply = asyncio.run_coroutine_threadsafe(
            self.client.call_tool(call.name, arguments), self.loop,
        ).result()
        payload = reply.structured_content
        if reply.is_error or not isinstance(payload, dict) or not isinstance(payload.get("value"), dict):
            raise RuntimeError(f"MCP could not execute the validated {call.name} call.")
        return payload["value"], payload["receipt_replayed"]


def run_with_mcp(execute):
    async def run():
        async with Client(room_server(), read_timeout_seconds=20) as client:
            store = MCPRoomStore(client, asyncio.get_running_loop())
            # Tool calls are submitted back to this loop from the agent's worker thread.
            result, _ = await asyncio.to_thread(execute, store)
            response = await client.read_resource(STATE_URI)
            if len(response.contents) != 1 or not isinstance(response.contents[0], TextResourceContents):
                raise RuntimeError("MCP room state resource has an unexpected format.")
            state = json.loads(response.contents[0].text)
            return result, RoomState(bookings=state["bookings"], reads=state["reads"])

    return asyncio.run(run())
