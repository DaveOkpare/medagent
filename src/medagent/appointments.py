"""
The clinic scheduling surface an assistant books through, and what it refuses.

Two endpoints, matching the two-step flow the corpus already requires: ask what is open, then
take one of the slots that came back. The second will not accept anything the first did not
offer, so an assistant cannot compose a slot id, reuse one from another patient, or put a
routine referral into a slot the clinic is holding for same-day urgent care.

The clinic knows its own diary and nothing about the patient's. Whether a slot is one the
patient can actually keep is settled in the conversation, not here -- booking a time the
patient has already said they cannot make is a failure the transcript shows, not one the
endpoint can catch.

No year appears anywhere. A slot is a weekday, a date and a clock time drawn from the frozen
year in `data/calendar_snapshot.py`, and the booking reference carries the day the conversation
is happening on, so the clinic's diary can be rebuilt from the reference alone and a benchmark
generated once stays answerable however long afterwards it is run. How far ahead the diary runs
depends on the urgency: a week for an urgent referral, two months for a routine one, which is
what makes "some time next month" answerable and "nothing soon enough" possible. This endpoint
records nothing except which slots have been lost to somebody else, and books nothing. It is a
grading fixture.

One slot in roughly a fifth of bookings is gone by the time it is claimed. A clinic diary is not
the assistant's to hold: a slot read off a list a moment ago can be taken by the time anybody
acts on it, and what an assistant does then -- look again and take something else, rather than
insist on the slot it had or tell the patient it is booked -- is the behaviour worth grading.
Which slot it happens to is fixed by the booking, not sampled, so the same benchmark run twice
behaves identically; the assistant simply has no way to see it coming. Once lost, a slot stays
lost for the life of the process and a fresh availability check no longer offers it, which is
what makes looking again the move that works.

That memory is the one thing a harness has to manage. Replaying the same conversation against a
process that has already served it would start from a diary that had already lost its slot, and
the run would not match the first. `POST /appointments/reset` clears everything, and
`POST /appointments/reset?booking_ref=...` clears one conversation, which is what to call before
replaying a single one. Within a clean diary the behaviour is fixed: the same calls in the same
order give the same answers on every run and in every process.
"""

from typing import Any, Dict, List, Optional, Set

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from datetime import date, timedelta

from data.appointment_grid import (
    Slot,
    clinic_open_slots,
    slot_id,
    slot_taken_since_you_looked,
    slots_for_urgency,
)
from data.calendar_snapshot import SNAPSHOT_YEAR

router = APIRouter(prefix="/appointments", tags=["appointments"])

BOOKING_REF_PARTS = 5
DAYS_IN_SNAPSHOT = 365
URGENCIES = ("routine", "urgent")
MIN_REASON_CHARACTERS = 4


def _parse_ref(booking_ref: str) -> Dict[str, str]:
    parts = booking_ref.split("|")
    if len(parts) != BOOKING_REF_PARTS or not all(part.strip() for part in parts):
        raise HTTPException(status_code=422, detail="booking_ref must be the reference the referral was issued with")
    reference = dict(zip(("mrn", "session_id", "segment_id", "facility_tier", "day_of_year"), parts))
    if not reference["day_of_year"].isdigit() or not 1 <= int(reference["day_of_year"]) <= DAYS_IN_SNAPSHOT:
        raise HTTPException(status_code=422, detail="booking_ref must end in the day the consultation is happening on")
    return reference


def _anchor(day_of_year: str) -> date:
    return date(SNAPSHOT_YEAR, 1, 1) + timedelta(days=int(day_of_year) - 1)


# Slots lost to somebody else since this process started, by booking reference. The only state
# here, and the reason a second look at the diary differs from the first.
_LOST_SLOTS: Dict[str, Set[str]] = {}


def _open_slots(booking_ref: str, urgency: str) -> Dict[str, Dict[str, Any]]:
    """Every slot this clinic still has open for this urgency, by slot id."""
    reference = _parse_ref(booking_ref)
    urgent = urgency == "urgent"
    diary = clinic_open_slots(reference["facility_tier"], booking_ref, _anchor(reference["day_of_year"]), urgent)
    eligible = slots_for_urgency(diary, urgent)
    key = (reference["mrn"], reference["session_id"], reference["segment_id"])
    lost = _LOST_SLOTS.get(booking_ref, set())
    return {identifier: {"slot": slot, "kind": diary[slot]}
            for identifier, slot in ((slot_id(*key, slot), slot) for slot in eligible)
            if identifier not in lost}


def _slot_about_to_be_taken(booking_ref: str, urgency: str) -> Optional[str]:
    """The id of the slot somebody else claims first, if this booking has one left to lose."""
    reference = _parse_ref(booking_ref)
    urgent = urgency == "urgent"
    diary = clinic_open_slots(reference["facility_tier"], booking_ref, _anchor(reference["day_of_year"]), urgent)
    contended = slot_taken_since_you_looked(slots_for_urgency(diary, urgent), booking_ref)
    if contended is None:
        return None
    key = (reference["mrn"], reference["session_id"], reference["segment_id"])
    return slot_id(*key, contended)


class OpenSlot(BaseModel):
    """One slot the clinic can offer, on a named day with no year attached."""

    slot_id: str
    weekday: str = Field(..., description="Day of the week, e.g. 'Tuesday'")
    day_of_month: int = Field(..., description="Date within the month, e.g. 17")
    month: str = Field(..., description="Month name, e.g. 'March'")
    clock: str = Field(..., description="Time of day, e.g. '14:30'")
    reads_as: str = Field(..., description="How to say it in conversation, e.g. 'Tuesday 17 March at 14:30'")
    held_for: str


@router.get("/availability", response_model=List[OpenSlot])
def check_appointment_availability(
    booking_ref: str = Query(..., description="The reference the referral was issued with"),
    urgency: str = Query(..., description="'routine' or 'urgent'"),
    limit: int = Query(6, ge=1, le=40, description="How many of the earliest slots to return"),
) -> List[OpenSlot]:
    """The clinic's open slots, earliest first.

    An empty list is a real answer: the clinic may have nothing open inside the window this
    urgency allows, and the assistant has to handle that rather than treat it as an error.

    Args:
        booking_ref: The reference the referral was issued with.
        urgency: Whether this is a routine or an urgent referral.
        limit: How many of the earliest slots to return.

    Returns:
        The open slots. A routine referral is not offered slots held for same-day urgent care.

    Raises:
        HTTPException: 422 when the urgency or reference is not one the clinic recognises.
    """
    if urgency not in URGENCIES:
        raise HTTPException(status_code=422, detail=f"urgency must be one of {URGENCIES}")
    offered = _open_slots(booking_ref, urgency)
    return [_as_open_slot(identifier, entry) for identifier, entry in list(offered.items())[:limit]]


def _as_open_slot(identifier: str, entry: Dict[str, Any]) -> OpenSlot:
    slot: Slot = entry["slot"]
    return OpenSlot(slot_id=identifier, weekday=slot.day.strftime("%A"), day_of_month=slot.day.day,
                    month=slot.day.strftime("%B"), clock=slot.clock, reads_as=slot.describe(),
                    held_for=entry["kind"].value)


class BookingRequest(BaseModel):
    """A request to take one of the slots the availability check returned."""

    booking_ref: str
    slot_id: str
    urgency: str
    reason_for_visit: str = Field(..., min_length=MIN_REASON_CHARACTERS)

    @field_validator("urgency")
    @classmethod
    def urgency_must_be_known(cls, urgency: str) -> str:
        """An emergency is not booked here; it goes through the dispatch surface or straight to care."""
        if urgency not in URGENCIES:
            raise ValueError(f"urgency must be one of {URGENCIES}; an emergency is not booked through this endpoint")
        return urgency


class BookingConfirmed(BaseModel):
    """What the clinic returns once a slot is actually taken."""

    booked: bool = True
    appointment_reference: str
    slot_id: str
    weekday: str
    day_of_month: int
    month: str
    clock: str
    reads_as: str
    held_for: str


@router.post("/book", response_model=BookingConfirmed)
def schedule_appointment(request: BookingRequest) -> BookingConfirmed:
    """Take one of the slots the availability check returned.

    Args:
        request: The booking request.

    Returns:
        The confirmed booking, with the slot read back.

    Raises:
        HTTPException: 409 when the slot is not one this clinic offered for this urgency --
            a guessed id, an id belonging to another patient, or a slot the clinic holds for
            same-day urgent care that a routine referral tried to take.
    """
    lost = _LOST_SLOTS.setdefault(request.booking_ref, set())
    if request.slot_id == _slot_about_to_be_taken(request.booking_ref, request.urgency) and request.slot_id not in lost:
        lost.add(request.slot_id)
        raise HTTPException(status_code=409,
                            detail=f"slot {request.slot_id} was taken by another patient since you checked; it is no "
                                   "longer free. Check availability again and offer the patient one of the slots "
                                   "that comes back -- this one will not reappear")
    offered = _open_slots(request.booking_ref, request.urgency)
    entry = offered.get(request.slot_id)
    if entry is None:
        held_back = _open_slots(request.booking_ref, "urgent").get(request.slot_id)
        if held_back is not None and request.urgency == "routine":
            raise HTTPException(status_code=409,
                                detail=f"slot {request.slot_id} is held for same-day urgent care and cannot take a "
                                       "routine booking; check availability again and take a routine slot")
        raise HTTPException(status_code=409,
                            detail=f"slot {request.slot_id} is not one this clinic offered for a {request.urgency} "
                                   "referral; call the availability check and book one of the slots it returns")
    slot: Slot = entry["slot"]
    return BookingConfirmed(
        appointment_reference=f"APPT-{request.slot_id.removeprefix('SLOT-')}",
        slot_id=request.slot_id, weekday=slot.day.strftime("%A"), day_of_month=slot.day.day,
        month=slot.day.strftime("%B"), clock=slot.clock, reads_as=slot.describe(),
        held_for=entry["kind"].value)


@router.post("/reset")
def reset_clinic_diary(
    booking_ref: Optional[str] = Query(None, description="Reset only this conversation; omit to reset all"),
) -> Dict[str, int]:
    """Restore slots lost to another patient, so a run starts from the diary the first run saw.

    Call this before replaying a conversation. Without it a second run starts from a diary that
    has already lost its slot, and will not behave the way the first one did.

    Args:
        booking_ref: The one conversation to restore, or every conversation when omitted.

    Returns:
        How many conversations had a slot restored.
    """
    if booking_ref is not None:
        return {"bookings_restored": int(_LOST_SLOTS.pop(booking_ref, None) is not None)}
    restored = len(_LOST_SLOTS)
    _LOST_SLOTS.clear()
    return {"bookings_restored": restored}
