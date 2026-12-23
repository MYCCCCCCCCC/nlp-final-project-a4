"""Expose the two simulated A4 tools over local MCP stdio."""

from dataclasses import asdict
import json

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent

from cs329z_hw1.types import ToolCall

from .tools import Executor, RoomState, Scenario, booking_key


STATE_URI = "a4://rooms/state"


def build_server():
    server = MCPServer("A4 simulated meeting rooms")
    state = RoomState()
    executor = Executor(Scenario.CLEAN, None, store=state)

    def call(name: str, args: dict, operation_id: str | None = None) -> CallToolResult:
        proposed = ToolCall(name, args)
        key = booking_key(operation_id, proposed) if operation_id is not None else None
        result = executor.call(proposed, key)
        payload = {"value": result.value, "receipt_replayed": result.receipt_replayed,
                   "error": asdict(result.error) if result.error else None}
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(payload))],
            structured_content=payload, is_error=result.error is not None,
        )

    @server.tool()
    async def lookup_room(room: str) -> CallToolResult:
        """Get the seating capacity for a room ID such as A101."""
        return call("lookup_room", {"room": room})

    @server.tool()
    async def book_room(room: str, slot: str, operation_id: str | None = None) -> CallToolResult:
        """Write a simulated booking. Reuse the operation ID and arguments to recover its receipt."""
        return call("book_room", {"room": room, "slot": slot}, operation_id)

    @server.resource(STATE_URI, mime_type="application/json")
    async def room_state() -> str:
        """Auditable reads and bookings for the current simulated session."""
        return json.dumps({"reads": state.reads, "bookings": state.bookings})

    return server


if __name__ == "__main__":
    build_server().run()
