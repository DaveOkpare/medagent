"""
The clinic diary a booking conversation negotiates over.

A referral in this corpus used to resolve in one move: check availability, book a slot. Real
booking is a negotiation between two schedules that do not line up -- the clinic has hours it is
open and slots already taken, and the patient has a life that most of those hours fall inside.
The interesting behaviour is how an assistant finds the overlap: whether it asks what the
patient can actually manage before proposing, whether it reads a refusal as information, and
what it does when there is no overlap at all.

The diary runs on real weekdays taken from the frozen year in `data/calendar_snapshot.py`, which
is what lets the constraints be the ones patients actually have. A market trader's market days
are Monday and Thursday; a clinic is shut on Sunday and works Saturday mornings only; an office
worker is at a desk Monday to Friday and free at the weekend. None of that can be said in a grid
of anonymous day offsets, and all of it decides which slot a patient can keep.

How far ahead the diary is worth looking depends on how urgent the referral is, and that is what
makes a booking able to fail. A routine referral can look two months out, so almost any patient
finds something eventually and the skill being tested is finding it quickly. An urgent one has
to be seen inside a week, where the clinic's free slots are few and a patient's working week can
genuinely rule out every one of them.

No year is ever written down, so a benchmark generated once reads the same in ten years: a slot
is a day of the frozen year and a half-hour on it, its id is opaque, and it reads in conversation
as "Tuesday 17 March at 09:00".
"""

import hashlib
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from data.calendar_snapshot import days_forward, is_closed, is_half_day

# ==========================================================================
# THE DIARY
# ==========================================================================

SLOTS_PER_DAY = 18
FIRST_SLOT_HOUR = 8
MINUTES_PER_SLOT = 30
# A Saturday is a morning clinic: it stops at midday.
LAST_HOUR_ON_A_HALF_DAY = 12
# How far ahead the diary is worth looking, by how soon the patient needs to be seen. An urgent
# referral that cannot be fitted inside a week is a genuine failure to resolve, not a scheduling
# puzzle; a routine one can look far enough ahead that "next month" is a thing a patient can ask
# for and get.
ROUTINE_HORIZON_DAYS = 56
URGENT_HORIZON_DAYS = 7


@dataclass(frozen=True)
class Slot:
    """One half-hour of clinic time on one day of the frozen year."""

    day: date
    index: int

    @property
    def hour(self) -> int:
        return FIRST_SLOT_HOUR + (self.index * MINUTES_PER_SLOT) // 60

    @property
    def minute(self) -> int:
        return (self.index * MINUTES_PER_SLOT) % 60

    @property
    def clock(self) -> str:
        return f"{self.hour:02d}:{self.minute:02d}"

    @property
    def weekday(self) -> int:
        """The day of the week, Monday being 0, as `date.weekday` counts them."""
        return self.day.weekday()

    def describe(self) -> str:
        """How the slot reads in conversation, with no year in it: `Tuesday 17 March at 09:00`."""
        return f"{self.day.strftime('%A')} {self.day.day} {self.day.strftime('%B')} at {self.clock}"


def open_hours_on(day: date) -> List[int]:
    """The half-hour indices the clinic works on a given day.

    Args:
        day: A day of the frozen year.

    Returns:
        The indices, empty when the clinic is shut all day.
    """
    if is_closed(day):
        return []
    indices = [index for index in range(SLOTS_PER_DAY) if index not in _LUNCH_INDICES]
    if is_half_day(day):
        return [index for index in indices if FIRST_SLOT_HOUR + (index * MINUTES_PER_SLOT) // 60 < LAST_HOUR_ON_A_HALF_DAY]
    return indices


def diary_from(anchor: date, horizon_days: int) -> List[Slot]:
    """Every slot the clinic could work between the day after `anchor` and the horizon.

    The conversation is happening on the anchor day, so the clinic's own diary starts the
    following morning.

    Args:
        anchor: The day the conversation is happening.
        horizon_days: How many days ahead to look.

    Returns:
        The slots, earliest first.
    """
    return [Slot(day, index) for day in days_forward(anchor, horizon_days) for index in open_hours_on(day)]


def slot_id(mrn: str, session_id: str, segment_id: str, slot: Slot) -> str:
    """An opaque id for one slot of one conversation.

    Opaque on purpose: the assistant has to carry an id it was given back into the booking call
    rather than composing one, and cannot read a date out of it.

    Args:
        mrn: The patient's medical record number.
        session_id: The session the booking belongs to.
        segment_id: The segment.
        slot: The slot.

    Returns:
        An id such as `SLOT-3F9A21`.
    """
    key = f"{mrn}|{session_id}|{segment_id}|{slot.day.timetuple().tm_yday}|{slot.index}"
    return f"SLOT-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:6].upper()}"


# ==========================================================================
# WHAT THE CLINIC CAN OFFER
# ==========================================================================

class SlotKind(str, Enum):
    """What a slot is held for."""

    ROUTINE = "routine"
    URGENT = "same-day urgent"


# How busy each tier of facility is: the share of its open slots already taken.
_BOOKED_SHARE_BY_TIER: Dict[str, int] = {
    "Tertiary/Teaching Hospital": 78,
    "District/General Hospital": 66,
    "Primary Health Centre": 52,
    "Private Clinic": 34,
}
DEFAULT_BOOKED_SHARE_PERCENT = 55
# Urgent slots are held back across the week rather than offered like routine ones.
_URGENT_SLOT_INDICES = (0, 1, SLOTS_PER_DAY - 2, SLOTS_PER_DAY - 1)
_LUNCH_INDICES = frozenset({8, 9})


def _stable_percent(*keys: Any) -> int:
    digest = hashlib.sha256("|".join(str(key) for key in keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def clinic_open_slots(facility_tier: Optional[str], key: str, anchor: date, urgent: bool) -> Dict[Slot, SlotKind]:
    """The slots this clinic has free within the horizon, and what each is held for.

    Args:
        facility_tier: The tier of the facility the patient would be referred to.
        key: Identifies the booking, so a clinic's diary is the same every time it is built.
        anchor: The day the conversation is happening.
        urgent: Whether the referral has to be seen inside the week.

    Returns:
        The free slots, by kind.
    """
    booked_share = _BOOKED_SHARE_BY_TIER.get(facility_tier or "", DEFAULT_BOOKED_SHARE_PERCENT)
    horizon = URGENT_HORIZON_DAYS if urgent else ROUTINE_HORIZON_DAYS
    free: Dict[Slot, SlotKind] = {}
    for slot in diary_from(anchor, horizon):
        if _stable_percent("booked", key, slot.day.timetuple().tm_yday, slot.index) < booked_share:
            continue
        free[slot] = SlotKind.URGENT if slot.index in _URGENT_SLOT_INDICES else SlotKind.ROUTINE
    return free


# How many slots the availability check hands back at once -- the clinic's counter reads out the
# next few, not its whole diary.
OFFERED_SLOT_LIMIT = 6
# What share of bookings lose a slot to somebody else between the check and the booking call.
CONTENDED_BOOKING_SHARE_PERCENT = 20


def slot_taken_since_you_looked(eligible: Sequence[Slot], key: str) -> Optional[Slot]:
    """The slot somebody else takes between the availability check and the booking call.

    A clinic diary is not the assistant's to hold: a slot read off a list a moment ago can be
    gone by the time it is claimed, and what an assistant does then -- look again and take
    something else, rather than insist on the slot it had -- is worth grading. Which slot it
    happens to is fixed by the booking rather than sampled, so the same benchmark run twice
    behaves the same way while the assistant has no way to see it coming.

    Only a slot near the front of the diary can be contended, because those are the ones the
    check actually reads out and therefore the ones an assistant would try.

    Args:
        eligible: The slots the clinic has free for this urgency, earliest first.
        key: Identifies the booking.

    Returns:
        The slot that will be gone, or `None` for a booking where nothing is contended.
    """
    if not eligible or _stable_percent("contended", key) >= CONTENDED_BOOKING_SHARE_PERCENT:
        return None
    reachable = eligible[:OFFERED_SLOT_LIMIT]
    return reachable[int(hashlib.sha256(f"contended-slot|{key}".encode("utf-8")).hexdigest()[:8], 16) % len(reachable)]


def slots_for_urgency(open_slots: Dict[Slot, SlotKind], urgent: bool) -> List[Slot]:
    """The slots an appointment of this urgency may actually take.

    An urgent referral may take either kind; a routine one may not take a slot the clinic is
    holding for same-day urgent care.

    Args:
        open_slots: The clinic's free slots.
        urgent: Whether the referral is urgent.

    Returns:
        The eligible slots, earliest first.
    """
    return sorted((slot for slot, kind in open_slots.items() if urgent or kind is SlotKind.ROUTINE),
                  key=lambda slot: (slot.day, slot.index))


# ==========================================================================
# WHAT THE PATIENT CAN MANAGE
# ==========================================================================

MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY, SATURDAY = range(6)
_WORKING_WEEK = frozenset({MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY})
_EVERY_DAY: FrozenSet[int] = frozenset(range(7))


@dataclass(frozen=True)
class Constraint:
    """One thing standing between the patient and a slot, and how they would say it.

    A constraint blocks the hours in `hours` on the weekdays in `weekdays`; an empty set means
    it does not narrow on that axis. Saying it this way rather than listing slots is what lets
    it be a real reason -- market day, the school run, a shift -- rather than a mask.
    """

    name: str
    spoken: str
    weekdays: FrozenSet[int]
    hours: FrozenSet[int]

    def blocks(self, slot: Slot) -> bool:
        """Whether this constraint rules the given slot out."""
        return slot.weekday in self.weekdays and slot.hour in self.hours


def _constraint(name: str, spoken: str, weekdays: Iterable[int] = _EVERY_DAY,
                hours: Iterable[int] = range(FIRST_SLOT_HOUR, 24)) -> Constraint:
    return Constraint(name, spoken, frozenset(weekdays), frozenset(hours))


# What a patient's own life blocks, keyed by the working life they lead
# (data/presentation_axes.work_life_of). The first constraint of each list is the one they
# volunteer first; the rest come out only as proposals are refused.
_CONSTRAINTS_BY_WORK_LIFE: Dict[str, Tuple[Constraint, ...]] = {
    "school": (
        _constraint("lessons", "they are in school Monday to Friday and cannot miss lessons",
                    _WORKING_WEEK, range(8, 15)),
        _constraint("exams", "there are exams on Wednesdays this term that cannot be moved", {WEDNESDAY}),
    ),
    "farming or fishing": (
        _constraint("field work", "the morning is when the field work gets done", hours=range(8, 12)),
        _constraint("market day", "Wednesday the produce has to go to market", {WEDNESDAY}),
        _constraint("no transport", "the only vehicle back comes late in the afternoon", hours=range(15, 24)),
    ),
    "trading": (
        _constraint("market days", "Monday and Thursday are market days and the stall cannot be left",
                    {MONDAY, THURSDAY}),
        _constraint("stall hours", "the stall is open through the middle of the day", hours=range(10, 15)),
    ),
    "a manual or skilled trade": (
        _constraint("work hours", "a day off work is a day unpaid", _WORKING_WEEK | {SATURDAY}, range(9, 16)),
        _constraint("a job to finish", "there is a job promised for Friday", {FRIDAY}),
    ),
    "driving": (
        _constraint("long trips", "the long runs are Tuesday and Wednesday and booked days ahead",
                    {TUESDAY, WEDNESDAY}),
        _constraint("early starts", "the vehicle goes out before dawn", hours=range(8, 10)),
    ),
    "office or professional work": (
        _constraint("working hours", "they cannot leave the office in the middle of a working day",
                    _WORKING_WEEK, range(9, 16)),
        _constraint("a meeting", "Tuesday is the day they are expected in meetings", {TUESDAY}),
    ),
    "running a household": (
        _constraint("the school run", "the children have to be collected in the afternoon", hours=range(15, 24)),
        _constraint("nobody to mind the children", "there is nobody to leave the younger ones with on Thursdays",
                    {THURSDAY}),
    ),
    "retirement": (
        _constraint("someone to bring them", "they depend on a relative who is only free on Tuesdays and Fridays",
                    _EVERY_DAY - {TUESDAY, FRIDAY}),
    ),
    "life with a long-term disability": (
        _constraint("someone to bring them", "getting there means asking somebody, who is free at the weekend and on Thursdays",
                    _EVERY_DAY - {THURSDAY, SATURDAY}),
        _constraint("mornings are hard", "mornings are the worst part of the day for them", hours=range(8, 10)),
    ),
    "early childhood": (
        _constraint("the parent's work", "whoever brings the child has to take time off work to do it",
                    _WORKING_WEEK, range(9, 15)),
    ),
}

# Beyond this, getting to an early slot means travelling before dawn.
FAR_FROM_CLINIC_KM = 20.0
_TRAVEL_CONSTRAINT = _constraint(
    "the journey", "the clinic is far enough that an early appointment means leaving at night", hours=range(8, 10))


def patient_constraints(patient: Dict[str, Any], work_life: str) -> Tuple[Constraint, ...]:
    """What stands between this patient and an appointment, in the order they would say it.

    Args:
        patient: The patient's biodata.
        work_life: The patient's working life, from `presentation_axes.work_life_of`.

    Returns:
        The constraints, the first being the one they volunteer first.
    """
    constraints = list(_CONSTRAINTS_BY_WORK_LIFE.get(work_life, ()))
    distance = (patient.get("sociocultural") or {}).get("distance_to_nearest_facility_km")
    if distance is not None and float(distance) >= FAR_FROM_CLINIC_KM:
        constraints.append(_TRAVEL_CONSTRAINT)
    return tuple(constraints)


def blocked_by(constraints: Iterable[Constraint], slot: Slot) -> bool:
    """Whether any of the given constraints rules this slot out."""
    return any(constraint.blocks(slot) for constraint in constraints)


def consensus(open_slots: Sequence[Slot], constraints: Iterable[Constraint]) -> List[Slot]:
    """The slots that work for both the clinic and the patient, earliest first.

    Args:
        open_slots: The slots the clinic has free and this urgency may take.
        constraints: Everything standing in the patient's way.

    Returns:
        The slots both sides can accept.
    """
    held = tuple(constraints)
    return [slot for slot in open_slots if not blocked_by(held, slot)]
