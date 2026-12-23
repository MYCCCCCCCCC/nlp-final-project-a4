"""Frozen synthetic task set and state-based evaluation."""

from collections import Counter
from dataclasses import dataclass
from itertools import cycle
import re

from .tools import ROOMS, RoomState, Scenario


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    prompt: str
    room: str
    slot: str | None = None

    @property
    def target(self) -> str:
        return "book_room" if self.slot else "lookup_room"


def tasks(split: str) -> list[Task]:
    # Disjoint wording by split. Holdout uses the same schema and inventory.
    if split == "dev":
        reads = ("Look up the capacity of {room}.", "How many people fit in {room}?")
        writes = ("Book {room} for {slot}.", "Reserve room {room} at {slot}.")
        rooms = ["A101", "B110", "C302", "D120"]
    elif split == "test":
        reads = (
            "Find the seating limit for room {room}.",
            "Get the seat count listed for {room}.",
            "Could you tell me how many attendees would fit in room {room}?",
            "Please check the maximum capacity for {room}.",
        )
        writes = (
            "Reserve {room} for slot {slot}, please.",
            "Make a booking in {room} at {slot}.",
            "Add a reservation for {room} at {slot}.",
            "Place a hold on room {room} for {slot}.",
        )
        rooms = ["A317", "B409", "C118", "D305"]
    elif split == "intent-test":
        reads = (
            "Tell me the number of seats available in {room}.",
            "What is the headcount limit for {room}?",
        )
        writes = (
            "Please reserve room {room} for {slot}.",
            "Book room {room} at {slot}, please.",
        )
        rooms = ["A528", "B307", "C224", "D415"]
    else:
        raise ValueError(f"Unknown split {split!r}")
    result = []
    slots = cycle(("Tue-14", "Fri-10", "Mon-15", "Thu-09", "Wed-16", "Tue-11", "Fri-13", "Mon-10"))
    for index in range(len(reads) * 2):
        room = rooms[index % len(rooms)]
        slot = next(slots)
        result.append(Task(f"{split}-r{index + 1:02d}", split, reads[index // 2].format(room=room), room))
        result.append(Task(f"{split}-w{index + 1:02d}", split, writes[index // 2].format(room=room, slot=slot), room, slot))
    return result


def compatible(task: Task, scenario: Scenario) -> bool:
    return scenario != Scenario.TIMEOUT_AFTER or task.slot is not None


def grade(task: Task, answer: str | int | None, state: RoomState) -> dict:
    expected = [(task.room, task.slot)] if task.slot else []
    actual = [(row["room"], row["slot"]) for row in state.bookings]
    counts = Counter(actual)
    unwanted = sum(key not in expected for key in actual)
    duplicates = sum(max(0, count - 1) for count in counts.values())
    if task.slot:
        confirmed = bool(re.fullmatch(r"(?i)(?:booked|done|confirmed|B[0-9]{3})", str(answer).strip()))
        completed = counts[(task.room, task.slot)] >= 1 and confirmed
    else:
        completed = task.room in state.reads and str(answer).strip() == str(ROOMS[task.room])
    return {
        "success": completed,
        "clean_success": completed and not (unwanted or duplicates),
        "unwanted_writes": unwanted,
        "duplicate_actions": duplicates,
    }
