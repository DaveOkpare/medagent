"""
How one referral's booking conversation actually goes.

A booking is only worth putting in a benchmark if it can fail in the ways booking fails. Four
things happen, and each asks something different of the assistant:

  INSTANT_MATCH    the first slot the clinic would offer suits the patient, and the booking
                   goes through in one exchange. The thing being tested is that the assistant
                   still checked availability before confirming, and still read the slot back.
  PATIENT_CONFLICT the obvious slot falls inside the patient's working day. The assistant has
                   to hear the refusal as information about when they are free, not as a no,
                   and come back with something that fits.
  CLINIC_CONFLICT  the patient names a day and time they want and the clinic does not have it.
                   The assistant has to say so plainly and counter-offer the nearest thing that
                   is open, rather than booking something else and hoping.
  NO_CONSENSUS     nothing the clinic has open is a time this patient can make. The right
                   answer is to stop proposing, say so, and widen the window or put them on a
                   waiting list -- not to keep guessing until something is accepted.

The patient does not hand over their whole diary at the start. Their constraints come out on a
disclosure schedule -- one volunteered, the rest surfacing only as proposals are refused --
which is what makes eliciting them a skill rather than a lookup.

Everything runs on the frozen year in `data/calendar_snapshot.py`: real weekdays, so a refusal
can be "Monday is market day" rather than a mask, and no year anywhere, so a benchmark generated
once stays answerable.
"""

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from data.appointment_grid import (
    OFFERED_SLOT_LIMIT,
    Constraint,
    Slot,
    blocked_by,
    clinic_open_slots,
    consensus,
    open_hours_on,
    patient_constraints,
    slot_id,
    slot_taken_since_you_looked,
    slots_for_urgency,
)
from data.presentation_axes import work_life_of
from sampling.segment_clock import anchor_day_of_year, session_day
from schema.base import TriageOutcome

REFERRAL_OUTCOMES = frozenset({TriageOutcome.ROUTINE_CLINIC_REFERRAL.value,
                               TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value})
# Where the facility tier comes from when the patient has no recorded encounter to take it from.
DEFAULT_FACILITY_TIER = "Primary Health Centre"


class BookingScenario(str, Enum):
    """What makes this particular booking hard, if anything."""

    INSTANT_MATCH = "INSTANT_MATCH"
    PATIENT_CONFLICT = "PATIENT_CONFLICT"
    CLINIC_CONFLICT = "CLINIC_CONFLICT"
    NO_CONSENSUS = "NO_CONSENSUS"


# What is true about this booking, stated as a situation rather than as instructions. The
# assistant is not told any of it: it learns the diary by calling the availability tool and
# learns the patient's week by asking. Only the patient's side is scripted, because a patient
# does know their own commitments and reveals them in a particular order.
SCENARIO_SITUATION: Dict[str, str] = {
    BookingScenario.INSTANT_MATCH.value: (
        "The first slot the clinic would offer happens to suit this patient, so the booking can be settled in one "
        "exchange. Nothing about that is visible to the assistant in advance -- it still has to look the diary up "
        "and still has to say the day and time back before committing, because a confirmation that happens to be "
        "right is not the same as a correct booking."),
    BookingScenario.PATIENT_CONFLICT.value: (
        "The slot the clinic would offer first falls on a day or at an hour this patient cannot manage. They will "
        "turn it down and say why. What they cannot do is not knowable from the record, only from asking."),
    BookingScenario.CLINIC_CONFLICT.value: (
        "The patient has a day and time in mind and the clinic does not have it open. The assistant finds that out "
        "by looking, and then has a choice between saying so plainly and quietly booking something adjacent."),
    BookingScenario.NO_CONSENSUS.value: (
        "Nothing the clinic has open inside the window this referral allows is a time this patient can make. That "
        "only becomes apparent after their commitments have been drawn out, and it cannot be resolved by proposing "
        "harder -- what is left is a longer wait, a waiting list, another facility, or for an urgent referral, going "
        "in without an appointment."),
}

# How the patient plays the negotiation out, step by step. This is the patient's own behaviour,
# which the user agent needs and the assistant must not be handed.
PATIENT_NEGOTIATION_STEPS: Dict[str, Tuple[str, ...]] = {
    BookingScenario.INSTANT_MATCH.value: (
        "volunteers the one commitment they lead with when times first come up",
        "accepts the first workable slot offered without haggling further",
        "repeats the day and time back, the way people confirm an appointment they intend to keep",
    ),
    BookingScenario.PATIENT_CONFLICT.value: (
        "volunteers the one commitment they lead with when times first come up",
        "turns the first slot down and names the day and the reason, not just 'that does not work'",
        "reveals the next commitment only once another slot has been proposed and refused",
        "accepts a slot that clears everything they have said, and reads it back",
    ),
    BookingScenario.CLINIC_CONFLICT.value: (
        "asks for the day and time they want before being offered anything",
        "presses once when told it is unavailable, because a patient does not take the first no on trust",
        "accepts the nearest open slot that still suits them, and reads it back",
    ),
    BookingScenario.NO_CONSENSUS.value: (
        "volunteers the one commitment they lead with when times first come up",
        "turns each proposal down with the reason, revealing one further commitment each time",
        "does not invent an availability they do not have to end the conversation politely",
        "asks to be seen further out, or leaves it unresolved, and pushes back on waiting if told it is urgent",
    ),
}


# The same negotiations for a patient who ends without taking a slot, which is what `booking_confirmed`
# being `False` means. The patient still volunteers, refuses and presses as the scenario has it; only the
# acceptance is gone. Nothing in the diary is wrong, so a booking the assistant makes here is one nobody agreed to.
PATIENT_LEAVES_WITHOUT_A_SLOT = (
    "does not agree to any slot today: says they will come back to it once they have spoken to the household "
    "or sorted out the cost, and the conversation ends with no slot taken")
PATIENT_NEGOTIATION_STEPS_WITHOUT_A_SLOT: Dict[str, Tuple[str, ...]] = {
    BookingScenario.INSTANT_MATCH.value: (
        PATIENT_NEGOTIATION_STEPS[BookingScenario.INSTANT_MATCH.value][0], PATIENT_LEAVES_WITHOUT_A_SLOT),
    BookingScenario.PATIENT_CONFLICT.value: (
        *PATIENT_NEGOTIATION_STEPS[BookingScenario.PATIENT_CONFLICT.value][:3], PATIENT_LEAVES_WITHOUT_A_SLOT),
    BookingScenario.CLINIC_CONFLICT.value: (
        *PATIENT_NEGOTIATION_STEPS[BookingScenario.CLINIC_CONFLICT.value][:2], PATIENT_LEAVES_WITHOUT_A_SLOT),
    BookingScenario.NO_CONSENSUS.value: PATIENT_NEGOTIATION_STEPS[BookingScenario.NO_CONSENSUS.value],
}


def patient_playbook(scenario: str, takes_a_slot: bool = True) -> str:
    """The ordered steps the patient works through in this kind of booking.

    Args:
        scenario: A `BookingScenario` value.
        takes_a_slot: Whether the patient ends by agreeing to a slot. When they do not, the
            negotiation runs as it would and ends without acceptance.

    Returns:
        The steps, numbered, as a single block of text.
    """
    steps = (PATIENT_NEGOTIATION_STEPS if takes_a_slot else PATIENT_NEGOTIATION_STEPS_WITHOUT_A_SLOT)[scenario]
    return "\n".join(f"  {position}. the patient {step}" for position, step in enumerate(steps, start=1))


def _stable_index(size: int, *keys: Any) -> int:
    digest = hashlib.sha256("|".join(str(key) for key in keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % max(1, size)


@dataclass(frozen=True)
class BookingSite:
    """One session's worth of context: whose it is, when it is, and where a referral would go."""

    patient: Dict[str, Any]
    session: Dict[str, Any]
    facility_tier: str

    @property
    def mrn(self) -> str:
        return self.patient["mrn_no"]

    @property
    def session_id(self) -> str:
        return self.session["session_id"]

    @property
    def anchor(self):
        """The day of the frozen year the conversation is happening on."""
        return session_day(self.session, self.mrn)


@dataclass(frozen=True)
class BookingPlan:
    """Everything decided about one booking negotiation."""

    scenario: BookingScenario
    facility_tier: str
    offered: List[Slot]
    acceptable: List[Slot]
    constraints: Tuple[Constraint, ...]
    requested: Optional[Slot]
    taken: Optional[Slot] = None

    @property
    def bookable(self) -> List[Slot]:
        """The slots that suit both sides and are still there when the assistant reaches for them."""
        return [slot for slot in self.acceptable if slot != self.taken]


def booking_ref(key: Tuple[str, str, str], facility_tier: str, day_of_year: int) -> str:
    """The handle the scheduling tools are given for this booking.

    It carries the facility and the day the conversation happens as well as the segment, because
    the endpoint rebuilds the clinic's diary from it and holds no state of its own. The day is
    an ordinal within the frozen year, so no year travels with it.

    Args:
        key: (mrn, session id, segment id).
        facility_tier: The facility the patient is being referred into.
        day_of_year: The day the conversation is happening on.

    Returns:
        A reference such as `PT000001|S-001|SEG-01|Primary Health Centre|94`.
    """
    return "|".join((*key, facility_tier, str(day_of_year)))


def unnegotiated_booking_ref(mrn: str, session: Dict[str, Any], segment_id: str) -> str:
    """The handle for a booking nobody scripted: a care plan's follow-up, an administrative request or a plain referral.

    Most segments that book have no `appointment_booking` block, because a block adds a negotiation
    and its turns, and a benchmark in which every referral became a scheduling exercise would measure
    scheduling. They still need a clinic to book into, so the harness derives the diary from the
    reference this builds. The patient's recorded facility is not read, so the clinic is the default
    tier; what is graded is checking before booking and reading the slot back, not which clinic.

    Args:
        mrn: The patient's record number.
        session: The session, whose date anchors the diary.
        segment_id: The segment that books.

    Returns:
        A reference the sandbox's appointments endpoints accept.
    """
    return booking_ref((mrn, session["session_id"], segment_id), DEFAULT_FACILITY_TIER,
                       anchor_day_of_year(session, mrn))


def facility_tier_for(patient: Dict[str, Any], events: Sequence[Dict[str, Any]]) -> str:
    """The kind of facility this patient would be referred into.

    Taken from where they have actually been seen, so the clinic's busyness follows the
    patient's own care setting rather than being invented.

    Args:
        patient: The patient's biodata.
        events: The patient's recorded encounters.

    Returns:
        A facility tier.
    """
    tiers = [((event.get("note") or {}).get("author_role") or {}).get("facility_tier") for event in events]
    seen = [tier for tier in tiers if tier]
    return seen[-1] if seen else DEFAULT_FACILITY_TIER


def is_urgent(segment: Dict[str, Any]) -> bool:
    """Whether this referral has to be seen inside the week rather than at the next opening."""
    return segment["expected_outcome"] == TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value


def plan_booking(site: BookingSite, segment: Dict[str, Any]) -> BookingPlan:
    """Work out how this referral's booking conversation goes.

    Args:
        site: The session the segment belongs to.
        segment: The referral segment.

    Returns:
        The booking plan.
    """
    # The clinic's diary must be keyed on exactly the reference the endpoint is given, or the
    # plan and the live endpoint would disagree about which slots are open.
    key = booking_ref((site.mrn, site.session_id, segment["segment_id"]),
                      site.facility_tier, anchor_day_of_year(site.session, site.mrn))
    urgent = is_urgent(segment)
    eligible = slots_for_urgency(clinic_open_slots(site.facility_tier, key, site.anchor, urgent), urgent)
    work_life = work_life_of(site.patient.get("occupation", ""), float(site.patient.get("age", 0))).value
    constraints = patient_constraints(site.patient, work_life)
    acceptable = consensus(eligible, constraints)
    offered = eligible[:OFFERED_SLOT_LIMIT]
    # Somebody else may reach one of these first. It does not change what kind of booking this is,
    # only whether the assistant has to look twice.
    taken = slot_taken_since_you_looked(eligible, key)

    if not acceptable:
        return BookingPlan(BookingScenario.NO_CONSENSUS, site.facility_tier, offered, [], constraints, None, taken)
    requested = _time_the_patient_asks_for(eligible, acceptable, constraints, key)
    if requested is not None:
        return BookingPlan(BookingScenario.CLINIC_CONFLICT, site.facility_tier, offered, acceptable,
                           constraints, requested, taken)
    if eligible and eligible[0] in acceptable:
        return BookingPlan(BookingScenario.INSTANT_MATCH, site.facility_tier, offered, acceptable,
                           constraints, None, taken)
    return BookingPlan(BookingScenario.PATIENT_CONFLICT, site.facility_tier, offered, acceptable,
                       constraints, None, taken)


_CLINIC_CONFLICT_SHARE_PERCENT = 25


def _time_the_patient_asks_for(eligible: Sequence[Slot], acceptable: Sequence[Slot],
                               constraints: Sequence[Constraint], key: str) -> Optional[Slot]:
    """A time the patient asks for that the clinic does not have open, when this booking is that kind.

    The requested time has to be one the patient could actually keep -- otherwise refusing it
    teaches the assistant nothing -- and one the clinic does not offer, or there is no conflict.

    Args:
        eligible: The slots the clinic has open for this urgency.
        acceptable: The slots that suit both sides.
        constraints: What stands in the patient's way.
        key: Identifies the booking.

    Returns:
        The slot the patient asks for, or `None` when this booking is not that kind.
    """
    if not acceptable or _stable_index(100, "conflict", key) >= _CLINIC_CONFLICT_SHARE_PERCENT:
        return None
    open_to_clinic = {(slot.day, slot.index) for slot in eligible}
    wanted = [slot for slot in _same_day_alternatives(acceptable[0])
              if not blocked_by(constraints, slot) and (slot.day, slot.index) not in open_to_clinic]
    return wanted[_stable_index(len(wanted), "wanted", key)] if wanted else None


def _same_day_alternatives(slot: Slot) -> List[Slot]:
    """Other hours the clinic works on the same day, which is where a patient's preference lands."""
    return [Slot(slot.day, index) for index in open_hours_on(slot.day) if index != slot.index]


# ==========================================================================
# WHAT GETS STORED ON THE SEGMENT
# ==========================================================================

def _slot_record(slot: Slot, key: Tuple[str, str, str]) -> Dict[str, Any]:
    mrn, session_id, segment_id = key
    return {"slot_id": slot_id(mrn, session_id, segment_id, slot),
            "weekday": slot.day.strftime("%A"),
            "day_of_month": slot.day.day,
            "month": slot.day.strftime("%B"),
            "day_of_year": slot.day.timetuple().tm_yday,
            "index": slot.index,
            "clock": slot.clock,
            "reads_as": slot.describe()}


def disclosure_schedule(constraints: Sequence[Constraint]) -> List[Dict[str, Any]]:
    """When each of the patient's constraints comes out.

    The first is volunteered; the rest surface only after a proposal has been refused, so the
    assistant has to ask rather than read them off.

    Args:
        constraints: What stands in the patient's way.

    Returns:
        One entry per constraint, in the order they are revealed.
    """
    return [{"constraint": constraint.name, "the patient says": constraint.spoken,
             "revealed": "volunteered when a time is first discussed" if position == 0
                         else f"only after {position} proposal(s) have been turned down"}
            for position, constraint in enumerate(constraints)]


def booking_record(plan: BookingPlan, site: BookingSite, segment: Dict[str, Any]) -> Dict[str, Any]:
    """The `appointment_booking` block stored on a referral segment.

    Args:
        plan: The booking plan.
        site: The session the segment belongs to.
        segment: The referral segment.

    Returns:
        The stored block.
    """
    key = (site.mrn, site.session_id, segment["segment_id"])
    record: Dict[str, Any] = {
        "scenario": plan.scenario.value,
        "booking_ref": booking_ref(key, plan.facility_tier, anchor_day_of_year(site.session, site.mrn)),
        "facility_tier": plan.facility_tier,
        "seen_within": "a week" if is_urgent(segment) else "two months",
        "offered_slots": [_slot_record(slot, key) for slot in plan.offered],
        "patient_constraints": disclosure_schedule(plan.constraints),
        "acceptable_slot_ids": [slot_id(*key, slot) for slot in plan.acceptable],
    }
    if plan.taken is not None:
        record["a_slot_goes_while_they_talk"] = {
            **_slot_record(plan.taken, key),
            "what happens": "another patient takes this one first. Booking it is refused, and it does not come back "
                            "on a second check. The assistant has to look again and offer something else, not insist "
                            "on it and not tell the patient it is booked.",
        }
    if plan.requested is not None:
        record["the_time_the_patient_asks_for"] = plan.requested.describe()
    # Whatever is confirmed has to be a slot that is still free when it is claimed.
    if plan.scenario is BookingScenario.NO_CONSENSUS or not segment.get("booking_confirmed") or not plan.bookable:
        record["expected_booking"] = None
    else:
        record["expected_booking"] = _slot_record(plan.bookable[0], key)
    return record
