"""Conservative authorization for a single explicit booking request."""

import re

from .tools import ROOMS, ROOM_PATTERN, SLOT_PATTERN


BOOKING_REQUEST = re.compile(
    rf"(?:please )?(?:book |reserve |make a booking (?:in |for )|"
    rf"add a reservation for |place a hold on )(?:room )?"
    rf"(?P<room>{ROOM_PATTERN}) (?:for(?: slot)?|at) (?P<slot>{SLOT_PATTERN})"
    r"(?:,? please)?[.!]?",
    re.IGNORECASE | re.ASCII,
)


def explicit_booking(request: str) -> tuple[str, str] | None:
    """Read the booking target from the original user message alone."""
    match = BOOKING_REQUEST.fullmatch(" ".join(request.split()))
    if match is None:
        return None
    room, slot = match.group("room").upper(), match.group("slot").capitalize()
    if room in ROOMS:
        return room, slot
    return None
