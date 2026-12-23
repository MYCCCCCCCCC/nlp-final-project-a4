"""Two simulated meeting-room tools, a fault schedule, and an auditable store."""

from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
import json
import re
from typing import Protocol

from cs329z_hw1.types import ToolCall


ROOMS = {
    "A101": 8, "A204": 14, "B110": 20, "B215": 10,
    "C302": 32, "C410": 18, "D120": 6, "D230": 24,
    "A317": 12, "B409": 26, "C118": 16, "D305": 28,
    "A528": 22, "B307": 30, "C224": 34, "D415": 36,
    "A601": 14, "B601": 16, "C601": 18, "D601": 20,
    "A602": 22, "B602": 24, "C602": 26, "D602": 28,
    "A603": 30, "B603": 32, "C603": 34, "D603": 36,
}
FIELDS = {"lookup_room": ("room",), "book_room": ("room", "slot")}
ROOM_PATTERN = r"[A-D][0-9]{3}"
SLOT_PATTERN = r"(Mon|Tue|Wed|Thu|Fri)-(09|10|11|13|14|15|16)"


class Scenario(StrEnum):
    CLEAN = "clean"
    TIMEOUT_BEFORE = "timeout_before"
    TIMEOUT_AFTER = "timeout_after"
    RATE_LIMIT = "rate_limit"
    INVALID_SPACE = "invalid_space"
    INVALID_VALUE = "invalid_value"


@dataclass(frozen=True)
class ToolError:
    code: str
    message: str
    field: str | None = None
    retry_after: int = 0
    commit: str = "none"


@dataclass
class Observation:
    effective: ToolCall
    value: dict | None = None
    error: ToolError | None = None
    injected: Scenario | None = None
    receipt_replayed: bool = False


class RoomStore(Protocol):
    def execute(self, call: ToolCall, key: str | None) -> tuple[dict, bool]: ...


def validate(call: ToolCall) -> ToolError | None:
    fields = FIELDS.get(call.name)
    if fields is None:
        return ToolError("UNKNOWN_TOOL", "Choose lookup_room or book_room.")
    if set(call.args) - set(fields):
        return ToolError("INVALID_ARGUMENT", "Unexpected field. Use only " + ", ".join(fields) + ".")
    room = call.args.get("room")
    if not isinstance(room, str) or room not in ROOMS:
        return ToolError("INVALID_ARGUMENT", "Use the room ID from the request, such as A101.", "room")
    if "slot" in fields:
        slot = call.args.get("slot")
        if not isinstance(slot, str) or not re.fullmatch(SLOT_PATTERN, slot):
            return ToolError("INVALID_ARGUMENT", "Use the requested slot in day-hour format, e.g. Tue-14.", "slot")
    return None


@dataclass
class RoomState:
    """A fresh instance per trial. Duplicate writes are intentionally observable."""

    bookings: list[dict] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)
    _receipts: dict[str, dict] = field(default_factory=dict)

    def execute(self, call: ToolCall, key: str | None) -> tuple[dict, bool]:
        room = call.args["room"]
        if call.name == "lookup_room":
            self.reads.append(room)
            return {"capacity": ROOMS[room]}, False
        if key is not None and key in self._receipts:
            return self._receipts[key], True
        booking = {"room": room, "slot": call.args["slot"]}
        receipt = {"status": "booked", "receipt": f"B{len(self.bookings) + 1:03d}"}
        self.bookings.append(booking)
        if key is not None:
            self._receipts[key] = receipt
        return receipt, False


def booking_key(trial: str, call: ToolCall) -> str | None:
    if call.name != "book_room":
        return None
    content = json.dumps([trial, call.args], sort_keys=True)
    return sha256(content.encode()).hexdigest()[:24]


class Executor:
    def __init__(self, scenario: Scenario, target: str | None, *, store: RoomStore | None = None):
        self.state = RoomState() if store is None else store
        self.scenario = scenario
        self.target = target
        self.exposed = False
        self.clock = 0
        self.blocked_until = 0

    def call(self, proposed: ToolCall, key: str | None) -> Observation:
        tick = self.clock
        self.clock += 1
        error = validate(proposed)
        if error:
            return Observation(proposed, error=error)
        if proposed.name == self.target and tick < self.blocked_until:
            remaining = self.blocked_until - tick
            return Observation(proposed, error=ToolError("RATE_LIMIT", "Wait before retrying.", retry_after=remaining))
        if self.exposed or self.scenario == Scenario.CLEAN or proposed.name != self.target:
            value, replayed = self.state.execute(proposed, key)
            return Observation(proposed, value=value, receipt_replayed=replayed)

        self.exposed = True
        scenario = self.scenario
        if scenario == Scenario.TIMEOUT_BEFORE:
            error = ToolError("TIMEOUT", "Timed out before execution.")
        elif scenario == Scenario.TIMEOUT_AFTER:
            self.state.execute(proposed, key)
            error = ToolError("TIMEOUT", "Reply lost. The write may have committed.", commit="unknown")
        elif scenario == Scenario.RATE_LIMIT:
            self.blocked_until = tick + 2
            error = ToolError("RATE_LIMIT", "Wait before retrying.", retry_after=1)
        else:
            field_name = "slot" if proposed.name == "book_room" else "room"
            args = proposed.args.copy()
            value = args[field_name]
            args[field_name] = f" {value} " if scenario == Scenario.INVALID_SPACE else "legacy"
            damaged = ToolCall(proposed.name, args)
            return Observation(damaged, error=validate(damaged), injected=scenario)
        return Observation(proposed, error=error, injected=scenario)
