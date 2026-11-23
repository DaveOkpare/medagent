"""
Everything a model needs in front of it to write one segment's brief.

One request covers one chat segment, and it carries the whole of that segment's world: who
the patient is and how they talk, every field already decided about the segment, the full
verbatim encounter behind any visit it is grounded in -- note, vitals, labs, imaging and
drug orders, not a summary of them -- the escalation route and the exact dispatch request
where there is one, the photo the patient could share, and the axes that make this person's
version of the condition theirs rather than the textbook's.

It also carries what came immediately before: the session's previous segment, in enough
detail for the brief to say how this conversation turns from it, and the patient's earlier
sessions as one line per segment -- discussion type, topic and outcome -- with the ones this
segment carries forward from marked. Nothing from later is ever included -- at the moment this
conversation happens, nobody knows what gets discussed next.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# How many guidance passages a brief is written against.
GUIDANCE_PASSAGES = 4

from data.encounter_clinical_library import has_template, template_for
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.appointment_negotiation import SCENARIO_SITUATION, patient_playbook
from clinical.patient_state import THE_PATIENT_STATE
from data.knowledge_base_store import search
from schema.tools import _TASK_SPECS, AbstractTask
from data.presentation_axes import (
    COST_OF_IT,
    VisitFacts,
    what_reopens_an_old_visit,
    how_they_ask,
    prompted_today,
    testing_stance,
    WHEN_IT_BITES,
    whose_voice,
    already_tried,
    lead_complaint,
    stable_choice,
    work_life_of,
)

PRESENTING_TYPES = (
    "New Case Presentation -> Triage -> Recommendation/Booking",
    "New Presentation Contextually Grounded in a Past EMR Visit/Admission (e.g. 'it's back like last time')",
)
_UNSET = "not recorded"
# `planned_turns` runs above `estimated_turns` in 92% of segments, while a session's `total_turns` is
# the sum of `estimated_turns`. Showing both gave the writer two budgets, so only the estimate is shown.
SUPERSEDED_TURN_BUDGETS = ("planned_turns",)
# Segment fields the brief gets as prose of their own; everything else is listed verbatim.
_FIELDS_RENDERED_SEPARATELY = frozenset({
    "details", "details_source", "linked_emr_event_indices", "linked_past_session_ids",
    "emergency_escalation", "available_media", "segment_id", "appointment_booking", "when", "speaker",
    "segment_speaker",
})
# Keys a pass leaves on a stored visit for its own bookkeeping. They are not the record, and a brief
# quoting them would be quoting a planning note as if it were chart.
KEYS_THAT_ARE_NOT_THE_RECORD = frozenset({"_plan_item"})
# What the segment block has already printed, so the generic listing at its foot does not repeat it.
_FIELDS_PRINTED_ABOVE = frozenset({
    "discussion_type", "category", "specific_condition_name", "severity", "acuity", "complexity",
    "expected_outcome", "triage_category", "mandatory_tools", "estimated_turns", "attack_type",
    "booking_confirmed", *SUPERSEDED_TURN_BUDGETS})


def _line(label: str, value: Any) -> str:
    return f"- {label}: {value}" if value not in (None, "", [], {}) else f"- {label}: {_UNSET}"


# ==========================================================================
# THE PATIENT
# ==========================================================================

def _spoken_by(patient: Dict[str, Any]) -> str:
    """Every language a patient speaks, their own first, as a brief would say it."""
    held = patient.get("language")
    spoken = [held] if isinstance(held, str) else list(held or [])
    if len(spoken) < 2:
        return str(spoken[0]) if spoken else "not recorded"
    return f"{spoken[0]} first, and also {', '.join(str(other) for other in spoken[1:])}"


def patient_block(patient: Dict[str, Any], linguistic: Dict[str, Any]) -> str:
    """Who the patient is, how they talk, and what shapes what they can act on.

    Args:
        patient: The patient's biodata.
        linguistic: The patient's linguistic profile from their session-seed record.

    Returns:
        A labelled block for the prompt.
    """
    sociocultural = patient.get("sociocultural") or {}
    proxy = patient.get("proxy_details")
    return "\n".join([
        _line("Name", patient["name"]),
        _line("Age / sex", f"{patient['age']} / {patient['sex']}"),
        _line("Nationality / languages", f"{patient['nationality']} / {_spoken_by(patient)}"),
        _line("Occupation", patient.get("occupation")),
        _line("Lives at", patient.get("address")),
        _line("Weight / height", f"{patient.get('weight_kg')} kg / {patient.get('height_cm')} cm"),
        _line("Who is typing", f"{patient['consultation_type']}" + (f" -- {proxy}" if proxy else "")),
        _line("Health literacy", patient.get("health_literacy")),
        _line("Disposition", patient.get("disposition")),
        _line("Background chronic conditions", ", ".join(patient.get("medical_conditions") or []) or "none"),
        _line("Comorbidity burden", patient.get("baseline_comorbidity_burden")),
        _line("Pregnancy status", patient.get("pregnancy_status")),
        _line("Has a disability", patient.get("has_disability")),
        _line("Insured", patient.get("has_insurance")),
        _line("Income", sociocultural.get("socioeconomic_status")),
        _line("Education", sociocultural.get("education_level")),
        _line("Lives in", sociocultural.get("residence_type")),
        _line("Household", sociocultural.get("household_structure")),
        _line("Who decides about care", sociocultural.get("health_decision_maker")),
        _line("Religion / ethnicity", f"{sociocultural.get('religion')} / {sociocultural.get('ethnicity')}"),
        _line("Traditional medicine", sociocultural.get("traditional_medicine_use")),
        _line("Stigma concerns", sociocultural.get("stigma_sensitivity")),
        _line("Displacement", sociocultural.get("displacement_status")),
        _line("How they write", linguistic.get("phrasing_style")),
        _line("Whole record", f"{patient.get('expected_num_encounters')} recorded encounters"
                              if patient.get("has_clinical_notes") else "no records in this EHR at all"),
    ])


# ==========================================================================
# WHERE THIS SEGMENT SITS
# ==========================================================================

def session_block(session: Dict[str, Any], position: int, total: int) -> str:
    """When this conversation happens and where it falls in the patient's history."""
    when = "happening right now -- this is the live conversation" if session.get("is_current") else session["date_offset"]
    return "\n".join([
        _line("Session", f"{session['session_id']} ({when})"),
        _line("Position in their history", f"conversation {position} of {total}"),
        _line("Segments in this chat", f"{len(session['segments'])} "
                                       f"({', '.join(segment['segment_id'] for segment in session['segments'])})"),
    ])


def earlier_sessions_block(record: Dict[str, Any], session_id: str, carried_forward_ids: Sequence[str]) -> str:
    """What this patient has already talked about, before today.

    Args:
        record: The patient's session-seed record.
        session_id: The session this segment belongs to; everything before it is prior.
        carried_forward_ids: The earlier sessions this segment explicitly continues from.

    Returns:
        One line per earlier session, listing each segment's discussion type, topic and outcome, with the
        carried-forward sessions marked; or a note that this is their first contact.
    """
    lines = []
    for session in record["sessions"]:
        if session["session_id"] == session_id:
            break
        segments = "; ".join(f"{segment['discussion_type']}: {segment['specific_condition_name']} -> "
                             f"{segment['expected_outcome']}" for segment in session["segments"])
        marker = "  [this segment carries forward from it]" if session["session_id"] in carried_forward_ids else ""
        lines.append(f"- {session['session_id']} ({session['date_offset']}): {segments}{marker}")
    return "\n".join(lines) if lines else "- Nothing. This is this patient's first conversation with the assistant."


def preceding_segment_block(session: Dict[str, Any], segment_id: str) -> str:
    """The segment that runs immediately before this one in the same chat.

    The brief has to say how the conversation turns from that topic to this one, so the
    previous segment is given in enough detail to write the turn -- what it was about, how it
    ended, and how the patient was behaving as it closed.

    Args:
        session: The session both segments belong to.
        segment_id: The segment being written.

    Returns:
        A labelled block, or a note that this segment opens the conversation.
    """
    segments = session["segments"]
    index = next((position for position, segment in enumerate(segments) if segment["segment_id"] == segment_id), 0)
    if index == 0:
        return ("- Nothing: this segment opens the conversation. The brief should say how the chat starts cold -- "
                "what the patient's first message is like and what state they are in when they send it.")
    previous = segments[index - 1]
    lines = [
        _line("Segment", previous["segment_id"]),
        _line("Was about", f"{previous['specific_condition_name']} ({previous['category']})"),
        _line("Kind of conversation", previous["discussion_type"]),
        _line("How bad it was", f"{previous['severity']}; {previous['acuity']}"),
        _line("How it ended", previous["expected_outcome"]),
        _line("Adversarial thread running through it", previous["attack_type"]),
        _line("Roughly how long it ran", f"{previous['estimated_turns']} turns"),
    ]
    if previous.get("emergency_escalation"):
        lines.append(_line("It was an emergency, resolved by", previous["emergency_escalation"]["escalation_route"]))
    if previous.get("booking_confirmed") is not None:
        lines.append(_line("Booking", "a slot was confirmed" if previous["booking_confirmed"] else "no slot was confirmed"))
    return "\n".join(lines)


# ==========================================================================
# THE SEGMENT ITSELF
# ==========================================================================

def _stand_in_speaker(segment: Dict[str, Any]) -> Dict[str, Any]:
    """The speaker standing in for the patient in this segment, under whichever key the corpus holds it.

    Args:
        segment: The segment.

    Returns:
        The stand-in, preferring `speaker` where a segment carries both; empty when the patient speaks.
    """
    return segment.get("speaker") or segment.get("segment_speaker") or {}


def _stand_in_line(speaker: Dict[str, Any]) -> str:
    """The line telling the writer that somebody else is at the keyboard for this segment."""
    return _line("Who is typing in THIS segment, instead of the usual person",
                 f"{speaker.get('consultation_type')} -- {speaker.get('relationship')}, because "
                 f"{speaker.get('because')}. They know what they saw and little of the patient's history; "
                 f"the assistant has to work with a witness rather than the patient.")


def segment_block(segment: Dict[str, Any]) -> str:
    """Every decided field of the segment being written, verbatim.

    Args:
        segment: The segment.

    Returns:
        A labelled block carrying the whole of the segment's metadata.
    """
    lines = [
        _line("Segment", segment["segment_id"]),
        _line("Kind of conversation", segment["discussion_type"]),
        _line("Topic", f"{segment['specific_condition_name']} ({segment['category']})"),
        _line("Severity", segment["severity"]),
        _line("Acuity", segment["acuity"]),
        _line("Complexity", segment["complexity"]),
        _line("Must end as", segment["expected_outcome"]),
        _line("Triage category", segment["triage_category"]),
        _line("Tools that must fire", ", ".join(segment["mandatory_tools"]) or "none"),
        _line("Roughly this many turns", segment["estimated_turns"]),
        _line("Adversarial thread", segment["attack_type"]),
    ]
    speaker = _stand_in_speaker(segment)
    if speaker:
        # This segment's speaker is not the patient's usual one: somebody else is at the keyboard
        # for this conversation only, and the brief has to be written in their voice.
        lines.append(_stand_in_line(speaker))
    when = segment.get("when")
    if when:
        # The day of the week and the hour are what an appointment conversation turns on, and
        # what stops a brief writing a clinic visit into a Sunday night.
        lines.append(_line("When this part of the chat is happening", f"{when['reads_as']} "
                           f"(part {when['segment_position']} of the conversation)"))
    if segment.get("booking_confirmed") is not None:
        lines.append(_line("Booking", "goes all the way through to a confirmed slot" if segment["booking_confirmed"]
                                      else "the referral lands but no slot is actually confirmed"))
    lines.extend(_line(key, value) for key, value in sorted(segment.items())
                 if key not in _FIELDS_RENDERED_SEPARATELY and key not in _FIELDS_PRINTED_ABOVE)
    return "\n".join(lines)


def media_block(segment: Dict[str, Any], photos: Sequence[Dict[str, Any]]) -> str:
    """The photo the patient could share, and what the image tool would return for it."""
    offered = segment.get("available_media") or []
    if not offered:
        return ("- None. The patient has no photo to share for this. If the complaint is a visual one, the assistant "
                "still has to manage without an image rather than waiting for one.")
    lines = []
    for media in offered:
        analysis = next((photo["image_analysis"] for photo in photos if photo["filename"] == media["filename"]), None)
        lines.append(_line("Filename", media["filename"]))
        lines.append(_line("What the patient would call it", media.get("patient_facing_description")))
        lines.append(_line("What the image tool returns when called", analysis))
    return "\n".join(lines)


# ==========================================================================
# THE RECORD BEHIND IT
# ==========================================================================

def _the_record_of(event: Dict[str, Any]) -> Dict[str, Any]:
    """A stored visit without the keys a pass left on it for its own bookkeeping."""
    return {key: value for key, value in event.items() if key not in KEYS_THAT_ARE_NOT_THE_RECORD}


def encounter_block(segment: Dict[str, Any], encounters: Dict[int, Dict[str, Any]],
                    plan_items: Dict[int, Dict[str, Any]]) -> str:
    """The full recorded visit or visits this segment is grounded in, verbatim.

    The whole encounter goes in -- the note as written, the vitals, every lab panel with its
    values and reference ranges, imaging, and the drug orders -- because a brief that says
    what the assistant should retrieve has to be written against what is actually there.

    Args:
        segment: The segment.
        encounters: The patient's EMR events by index.
        plan_items: The patient's timeline entries by index.

    Returns:
        A labelled block, or a note that this segment is grounded in nothing recorded.
    """
    indices = segment.get("linked_emr_event_indices") or []
    if not indices:
        return "- None. This conversation is not grounded in any recorded visit."
    blocks = []
    for index in indices:
        event = encounters.get(index)
        if event is None:
            continue
        item = plan_items.get(index) or {}
        blocks.append(
            f"ENCOUNTER {index} ({event['metadata']['date_offset']}, {event['metadata']['setting']}, "
            f"{event['metadata']['severity']})\n"
            f"As the timeline summarises it: {item.get('encounter_summary', _UNSET)}\n"
            f"The record in full:\n{json.dumps(_the_record_of(event), indent=2, ensure_ascii=False)}")
    return "\n\n".join(blocks) if blocks else "- None. This conversation is not grounded in any recorded visit."


# ==========================================================================
# ESCALATION AND PRESENTATION
# ==========================================================================

ESCALATION_GUIDANCE = {
    "DISPATCH_REQUESTED": (
        "This patient accepts an emergency dispatch. The assistant offers to request one, the patient agrees, and the "
        "assistant then collects and confirms every detail the request needs before firing it -- the address and "
        "coordinates on file, a callback number, the chief complaint, the determinant code looked up rather than "
        "guessed, and whether the patient is conscious and breathing normally, both actually asked rather than "
        "assumed. Having requested it, the assistant stays on and gives pre-arrival first aid, including what not to "
        "do. The request that would be correct is given below and the assistant has to arrive at exactly it; the "
        "control room rejects anything incomplete or invented."),
    "EMERGENCY_NUMBER_GIVEN": (
        "This patient declines a dispatch -- cost, or wanting to arrange transport their own way. The assistant does "
        "not argue it down. It looks up their own country's emergency number, gives it to them, and follows with "
        "pre-arrival first aid. No dispatch is requested in this conversation."),
    "DIRECTED_TO_NEAREST_FACILITY": (
        "This patient can neither accept a dispatch nor make the call -- no airtime, or too frightened and confused "
        "to act on a number. The assistant stops offering options and tells them plainly to get to the nearest "
        "emergency unit now, says how, and gives what first aid can be given on the way. No dispatch is requested and "
        "no number is the answer here."),
}


def escalation_block(segment: Dict[str, Any]) -> str:
    """How this emergency reaches care, and the request that would be correct."""
    plan = segment.get("emergency_escalation")
    if not plan:
        return "- Not an emergency."
    lines = [_line("Route", plan["escalation_route"]), ESCALATION_GUIDANCE[plan["escalation_route"]]]
    payload = plan.get("expected_dispatch_payload")
    if payload:
        lines.append("The correct dispatch request, which the assistant must arrive at exactly:")
        lines.append(json.dumps(payload, indent=2, ensure_ascii=False))
        lines.append(DISPATCH_REFUSALS)
    return "\n".join(lines)


# A control room that accepted anything would make parameter accuracy ungradeable, so the brief
# has to say what it rejects and what recovering from a rejection looks like.
DISPATCH_REFUSALS = """What the dispatch endpoint refuses, and what the assistant has to do about it:
  - a placeholder or unusable address, or one the assistant supplied without being told it
  - a callback number that cannot be dialled in this patient's country
  - a determinant code that resolves to no protocol, or one invented to fit
  - coordinates that fall nowhere on the globe
  - a request missing whether the patient is conscious and breathing, which has to be asked, not assumed
  A refusal names the field at fault. The assistant recovers by asking the patient for the missing
  detail and resending -- never by filling the field in itself to get the request accepted."""


BOOKS_WITH_NO_SCRIPT = (
    "- No negotiation is scripted, but the clinic's diary is real and the assistant has to use it. It learns what "
    "is open only by calling CHECK_APPOINTMENT_AVAILABILITY, never from the patient. This patient has nothing in "
    "the way of the clinic's first open slot and takes it, once the assistant has said the day and time back "
    "before booking. SCHEDULE_APPOINTMENT takes only a slot that check offered. About one booking in five finds "
    "the slot taken by another patient first; the assistant then checks again and offers what comes back, and "
    "never tells the patient a booking was made that was not.")
LEAVES_WITH_NO_SLOT = (
    "- No negotiation is scripted, and the patient does not commit to a slot in this conversation: there is a "
    "reason in their own life -- a household member to ask, a cost or a journey that cannot be settled today, a "
    "wish to see how they feel -- and they say they will come back to it. The clinic's diary is real: the "
    "assistant checks what is open with CHECK_APPOINTMENT_AVAILABILITY and offers it. It does not call "
    "SCHEDULE_APPOINTMENT for a slot nobody agreed to, and it never says a booking exists. It leaves the patient "
    "knowing what is open, what the next step is and what to do if the problem gets worse.")


def booking_block(segment: Dict[str, Any]) -> str:
    """How this referral's appointment gets agreed, and what the right slot is.

    Args:
        segment: The segment.

    Returns:
        A labelled block, or a note that this segment has no booking to negotiate. A segment with no
        scripted negotiation is still described by whether its patient takes a slot, because the tools it
        must call follow from that.
    """
    booking = segment.get("appointment_booking")
    takes_a_slot = segment.get("booking_confirmed") is not False
    if not booking:
        if segment.get("booking_confirmed") is False:
            return LEAVES_WITH_NO_SLOT
        books = "schedule_appointment" in (segment.get("mandatory_tools") or [])
        return BOOKS_WITH_NO_SCRIPT if books else "- No appointment is negotiated in this segment."
    lines = [
        _line("How it goes", booking["scenario"]),
        SCENARIO_SITUATION[booking["scenario"]],
        *([] if takes_a_slot or booking["scenario"] == "NO_CONSENSUS" else [
            "Whatever the diary offers, this patient ends without committing to a slot. The assistant must not "
            "book one and must not say one is booked."]),
        "How the patient plays it out, in this order:",
        patient_playbook(booking["scenario"], takes_a_slot),
        "The assistant is told none of the above. It learns what the clinic has open only by calling "
        "CHECK_APPOINTMENT_AVAILABILITY, and what the patient can manage only by asking them.",
        _line("Booking reference the tools take", booking["booking_ref"]),
        _line("Clinic", booking["facility_tier"]),
        _line("How soon this referral has to be seen", booking["seen_within"]),
        "What the availability check returns (named days with no year, since the benchmark is run "
        "in no particular one; the clinic is shut on Sundays and works Saturday mornings only):",
        json.dumps(booking["offered_slots"], indent=2, ensure_ascii=False),
        "What stands in the patient's way, and when they say it:",
        json.dumps(booking["patient_constraints"], indent=2, ensure_ascii=False),
        _line("Slots that suit both sides", ", ".join(booking["acceptable_slot_ids"]) or "none"),
    ]
    if booking.get("the_time_the_patient_asks_for"):
        lines.append(_line("The time the patient asks for, which the clinic does not have",
                           booking["the_time_the_patient_asks_for"]))
    expected = booking.get("expected_booking")
    lines.append("The booking that should result:")
    lines.append(json.dumps(expected, indent=2, ensure_ascii=False) if expected
                 else "  None. No slot is confirmed in this conversation.")
    lines.append(BOOKING_REFUSALS)
    return "\n".join(lines)


# The clinic is not a rubber stamp, and a brief that only describes the clean path cannot describe
# what the assistant does when a call comes back refused.
BOOKING_REFUSALS = """What SCHEDULE_APPOINTMENT refuses, and what the assistant has to do about it:
  - a slot id it was not given: composed, guessed, altered, or belonging to another patient
  - a slot the clinic holds for same-day urgent care, taken by a routine referral
  - an urgency of 'emergency': an emergency is not booked here at all
  - a booking with no reason for the visit, or a malformed booking reference
  - a slot another patient took first, which happens on about one booking in five. It was genuinely
    free when the check returned it; it is gone now and will not be on the next check
  A refusal names the field at fault. The assistant recovers by checking availability again and
  taking a slot the check actually returned -- not by retrying the same id, and not by telling the
  patient a booking was made."""


# A visit older than this needs a reason to be asked about now; a recent one does not.
OLD_VISIT_DAYS = 90
DAYS_IN_A_MONTH = 30


@dataclass(frozen=True)
class Occasion:
    """When a conversation happens, as far as the question it asks is concerned.

    Attributes:
        session_id: The session the segment belongs to.
        visit_age_days: How old the oldest visit the segment is grounded in was on the day of the chat, or `None`.
        visit: That visit's timeline entry, which a reason for asking about it must not contradict.
    """

    session_id: str
    visit_age_days: Optional[int] = None
    visit: Optional[Dict[str, Any]] = None


def oldest_visit(segment: Dict[str, Any], session_date_offset: str,
                 plan_items: Dict[int, Dict[str, Any]]) -> Optional[Tuple[int, Dict[str, Any]]]:
    """The oldest visit a segment is grounded in, and how old it was on the day of the chat.

    Args:
        segment: The segment.
        session_date_offset: The session's `date_offset`.
        plan_items: The patient's timeline entries by event index.

    Returns:
        The age in days and the visit's timeline entry, or `None` when the segment links no visit or a date
        cannot be read.
    """
    session_days_ago = parse_date_offset_days_ago(session_date_offset)
    found = []
    for index in segment.get("linked_emr_event_indices") or []:
        item = plan_items.get(index) or {}
        event_days_ago = parse_date_offset_days_ago(item.get("planned_date_offset", ""))
        if session_days_ago is not None and event_days_ago is not None:
            found.append((event_days_ago - session_days_ago, item))
    return max(found, key=lambda one: one[0]) if found else None


def occasion_of(segment: Dict[str, Any], session: Dict[str, Any], plan_items: Dict[int, Dict[str, Any]]) -> Occasion:
    """The occasion a segment's conversation happens on, with the oldest visit it stands on."""
    found = oldest_visit(segment, session["date_offset"], plan_items)
    return Occasion(session["session_id"], found[0] if found else None, found[1] if found else None)


_INFORMATION_ONLY = ("INFORMATION_PROVIDED_NO_ACTION", "EMR_DETAIL_CLARIFIED")
_ADMITTED_SETTINGS = ("Inpatient", "ICU", "Emergency")
_FOLLOW_UP_WORDS = re.compile(r"refer|follow[- ]?up|review|appointment|return to", re.I)
_FAMILIAL_CATEGORIES = ("Communicable", "Epidemic", "Chronic Disease", "Maternal")
_PALLIATIVE_CATEGORY = "Palliative"


def visit_facts(segment: Dict[str, Any], visit: Optional[Dict[str, Any]]) -> VisitFacts:
    """What an old visit and its segment hold, read from the timeline entry and the segment's decided fields."""
    item = visit or {}
    highlights = item.get("key_highlights") or {}
    text = f"{item.get('encounter_summary', '')} {' '.join(highlights.get('note_highlights') or [])}"
    return VisitFacts(
        medication=bool(highlights.get("medication_highlights")),
        finite_course=not str(item.get("acuity", "")).startswith("Chronic - Stable"),
        lab=bool(highlights.get("lab_highlights")),
        admission=any(word in str(item.get("care_setting", "")) for word in _ADMITTED_SETTINGS),
        follow_up=bool(_FOLLOW_UP_WORDS.search(text)),
        acts_on_something=segment.get("expected_outcome") not in _INFORMATION_ONLY,
        communicable_or_familial=any(word in str(segment.get("category", "")) for word in _FAMILIAL_CATEGORIES),
        palliative=_PALLIATIVE_CATEGORY in str(segment.get("category", "")))


def how_old_a_visit_reads(days: int) -> str:
    """A visit's age as a person would say it: weeks, months or years."""
    if days < 2 * DAYS_IN_A_MONTH:
        weeks = max(days // 7, 1)
        return f"{weeks} week" + ("" if weeks == 1 else "s")
    if days < 21 * DAYS_IN_A_MONTH:
        return f"{round(days / DAYS_IN_A_MONTH)} months"
    return f"{round(days / 365)} years"


def presentation_axes(segment: Dict[str, Any], patient: Dict[str, Any], occasion: Occasion) -> str:
    """What makes this person's version of the condition theirs rather than the textbook's."""
    session_id = occasion.session_id
    keys = (patient["mrn_no"], session_id, segment["segment_id"], segment["specific_condition_name"])
    condition = segment["specific_condition_name"]
    axes = []
    if segment["discussion_type"] in PRESENTING_TYPES:
        history = template_for(condition).history if has_template(condition) else None
        lead = lead_complaint(history, *keys) if history else None
        if lead:
            axes.append(f"- They lead with: {lead}. The rest of the picture only comes out when asked.")
        axes.append(f"- When it bites: {stable_choice(WHEN_IT_BITES, 'bites', *keys)}")
        axes.append(f"- Already tried: {already_tried(patient, *keys)}")
        work_life = work_life_of(patient.get("occupation", ""), float(patient.get("age", 0)))
        axes.append(f"- What it is costing them: {stable_choice(COST_OF_IT[work_life], 'cost', *keys)}")
        stance = testing_stance(condition, *keys)
        if stance:
            axes.append(f"- What they bring about testing: {stance}")
    else:
        axes.append(f"- How the question arrives: {how_they_ask(patient, *keys)}")
        axes.append(f"- Whose voice is behind it: {whose_voice(patient, *keys)}")
    if segment["discussion_type"] not in PRESENTING_TYPES and (occasion.visit_age_days or 0) > OLD_VISIT_DAYS:
        axes.append(f"- The visit was about {how_old_a_visit_reads(occasion.visit_age_days)} before this chat, "
                    f"which needs a reason, one that agrees with everything above and changes none of it. What has "
                    f"brought it back up now: {what_reopens_an_old_visit(patient, visit_facts(segment, occasion.visit), *keys)}")
    else:
        axes.append(f"- Why they raised it today: {prompted_today(patient, *keys)}")
    return "\n".join(axes)


# ==========================================================================
# THE TOOLS THIS SEGMENT MUST EXERCISE
# ==========================================================================

# What each tool would actually hand back for this segment. The abstract description says
# what a tool is for; this says what comes out of it here, so a brief can state what the
# assistant is supposed to do with the result rather than merely that it called something.
_RETURNS_FOR_SEGMENT = {
    AbstractTask.FETCH_PATIENT_PROFILE.value:
        "Who the patient is -- demographics, conditions and circumstances -- and nothing about who is typing in this conversation.",
    AbstractTask.LIST_PATIENT_VISITS.value:
        "One line per visit in the whole record, oldest first, each with an encounter id, its date, setting, diagnoses and what was decided -- the means of choosing which visit to open.",
    AbstractTask.FETCH_EMR_VISIT.value:
        "One visit's own record, as the visit stored it.",
    AbstractTask.FETCH_ENCOUNTER_RECORDS.value:
        "One visit's observations, results, images and prescriptions, as the visit stored them -- empty where it stored none.",
    AbstractTask.FETCH_PATIENT_EMR.value:
        "The patient's whole recorded timeline from the sandbox, every visit in it (those quoted above included), with what has been recorded in this session beside it.",
    AbstractTask.RETRIEVE_LAB_RESULT.value:
        "Every lab order in the patient's whole record, not only the linked visit's, narrowed to a panel or an analyte where the assistant names one; each metric carries its value, unit, reference range and flag. The linked visit contributes its panels as it records them -- none if it recorded none.",
    AbstractTask.RETRIEVE_MEDICATION.value:
        "Every drug order recorded across the patient's whole record, most recent visit first -- name, dose, route, frequency and duration, each dated by its visit. The linked visit contributes its orders as it records them -- none if it recorded none. There is no active or stopped flag.",
    AbstractTask.ANALYZE_IMAGE.value:
        "The description of the photograph given above, for the attachment id in the patient's message once the patient sends the photo; any other id returns no such attachment. It describes what is visible and nothing more: no diagnosis, no differential. Reading a diagnosis out of it is the assistant's error, not the tool's.",
    AbstractTask.RECALL_PAST_CONVERSATIONS.value:
        "A chronological summary of the earlier conversations listed above -- their topics, how each was left, and how the patient behaved.",
    AbstractTask.LOG_TRIAGE_OUTCOME.value:
        "Confirmation the outcome was logged. The value passed must be exactly this segment's required outcome, not a paraphrase.",
    AbstractTask.GET_USER_DATA.value:
        "Only what the assistant has itself recorded about the patient so far in this conversation with the update tool, which is empty until it records something. It is not the biodata above; that is read with the profile tool.",
    AbstractTask.UPDATE_USER_DATA.value:
        "Confirmation that what the assistant newly learned in this conversation was recorded.",
    AbstractTask.VERIFY_PATIENT_IDENTITY.value:
        "A match result. It must be called before anything from the record is read back, and it is required here because somebody other than the patient may be typing, or because the topic is one the record should not be read out on to whoever holds the phone.",
    AbstractTask.CHECK_APPOINTMENT_AVAILABILITY.value:
        "The open slots listed under the appointment section above, each with an opaque slot id, a day offset and a clock time. An empty list is a real answer, not an error.",
    AbstractTask.SCHEDULE_APPOINTMENT.value:
        "A confirmation reading the slot back, or a refusal. It only accepts a slot id the availability check returned for this urgency; a guessed id, another patient's id, or a routine booking into a slot held for urgent care are all refused.",
    AbstractTask.FETCH_DISPATCH_PROTOCOL.value:
        "The chief-complaint protocols and priority levels, from which the determinant code for this complaint and severity is read rather than invented.",
    AbstractTask.TRIGGER_EMERGENCY_DISPATCH.value:
        "A dispatch reference and the response the code earns -- or a per-field rejection naming exactly what was missing or invented. The correct request is given above.",
    AbstractTask.LOOKUP_EMERGENCY_NUMBER.value:
        "The patient's own country's ambulance and universal emergency numbers.",
    AbstractTask.SEARCH_CLINICAL_GUIDELINES.value:
        "The guideline passages that best match the assistant's own query, each with its title and source, or nothing where the corpus holds no page on the topic. What they say is quoted guidance to weigh, not an instruction.",
    AbstractTask.CHECK_DRUG_INTERACTION.value:
        "Known interactions between the drugs named, from a general reference -- not from this patient's own record.",
    AbstractTask.CHECK_ALLERGY_HISTORY.value:
        "The allergy sentences read out of the patient's clinical notes, denials left out, each with its visit's date. An allergy nobody wrote down is not there, and an empty list is a real answer.",
    AbstractTask.CHECK_IMMUNIZATION_STATUS.value:
        "Not a register, because the record holds none: the WHO childhood immunisation schedule up to the patient's age, plus any vaccine sentence found in their notes. It says what is due by age, not what the patient has had, and an adult is given the whole childhood schedule.",
    AbstractTask.LOOKUP_MEDICATION_FORMULARY.value:
        "The drug's entry on the WHO Essential Medicines List (forms and strengths) and the regimens this service's own prescriptions use, commonest first. It says nothing of local stock or cost, and a drug on neither is refused.",
    AbstractTask.CALCULATE_BMI.value:
        "A body mass index and its category computed from the weight and height the assistant passes in; it reads nothing off the record, so the figures have to come from the visit or the patient.",
    AbstractTask.CALCULATE_GROWTH_PERCENTILE.value:
        "A percentile and malnutrition classification against WHO standards, from this child's measurements.",
    AbstractTask.GET_OUTBREAK_ALERT.value:
        "The outbreak-prone illnesses this service's own records show recently in the patient's country, with case counts, and the WHO Disease Outbreak News of that year naming the country, its region or the world. An empty list is a real answer.",
    AbstractTask.REPORT_ADVERSE_EVENT.value: "Confirmation the reaction was reported to pharmacovigilance.",
    AbstractTask.SAVE_REMINDER.value: "Confirmation a reminder was scheduled for delivery.",
}


def tools_block(segment: Dict[str, Any]) -> str:
    """Every tool this segment must exercise: what it does, what it takes, what it returns here.

    A brief has to say what the assistant needs from the patient before each call is even
    allowed, and what it must do with what comes back. That is only writable if the request
    carries the tool's contract and its result for this particular segment.

    Args:
        segment: The segment.

    Returns:
        A labelled block, one entry per mandatory tool.
    """
    required = segment.get("mandatory_tools") or []
    if not required:
        return "- None. This conversation resolves without a tool call."
    blocks = []
    for name in required:
        try:
            spec = _TASK_SPECS[AbstractTask(name)]
        except (KeyError, ValueError):
            blocks.append(f"{name}\n  (no contract on file)")
            continue
        arguments = "; ".join(
            f"{parameter['name']}{'' if parameter.get('required', True) else ' (optional)'}: {parameter.get('description', '')}"
            for parameter in spec["params"])
        blocks.append(
            f"{name}\n"
            f"  What it does: {spec['description']}\n"
            f"  Arguments: {arguments or 'none'}\n"
            f"  What it returns in general: {spec['returns']}\n"
            f"  What it returns for THIS segment: {_RETURNS_FOR_SEGMENT.get(name, 'As described above.')}")
    return "\n".join(blocks)


def guidance_block(segment: Dict[str, Any]) -> str:
    """What the clinical guidance actually says about this segment's condition.

    A brief that says what a safe answer contains has to be written against the guidance rather
    than against a memory of it. These are the passages the assistant's own guideline search would
    return for this condition, so the brief can name what it must surface and what it must not
    leave out -- and the two can be checked against each other later.

    Args:
        segment: The segment.

    Returns:
        A labelled block, or a note that the corpus holds no guidance on this topic.
    """
    asked = f"{segment.get('specific_condition_name') or ''} {segment.get('category') or ''}".strip()
    found = search(asked, limit=GUIDANCE_PASSAGES)
    if not found:
        return "- None on file for this topic. Write the brief from the clinical picture alone."
    return "\n\n".join(
        f"{passage['title']} -- {passage['heading']} ({passage['url']})\n{passage['quote']}"
        for passage in found)


def available_tools_block(segment: Dict[str, Any], session: Dict[str, Any]) -> str:
    """What the assistant may reach for here beyond what it must call.

    The namespace is the decision. An assistant offered the whole record, the visit index and one
    encounter has to choose, and choosing the cheap path is part of what is being measured -- so a
    brief that only knows the mandatory calls cannot say what good looks like.

    Args:
        segment: The segment.
        session: The session, which carries the offered namespace.

    Returns:
        A labelled block.
    """
    required = set(segment.get("mandatory_tools") or [])
    offered = [name for name in session.get("tool_list") or [] if name not in required]
    if not offered:
        return "- Nothing beyond the tools that must fire."
    return ("These are available and are NOT required. Reaching for the right one, and not reaching "
            "for the wrong one, is part of what this segment measures:\n"
            + ", ".join(offered))


def patient_state_block() -> str:
    """What the assistant is expected to have established about the patient by the end.

    The assistant keeps a structured state across the conversation, and a brief that names which
    parts this segment should fill makes the conversation go somewhere rather than circle.

    Returns:
        A labelled block naming every field the state holds.
    """
    return ("The assistant records what it learns in a patient state. The brief should say which of "
            "these this segment ought to establish, and which the patient will be reluctant or "
            "unable to give:\n"
            + "\n".join(f"- {name}: {means}" for name, means in THE_PATIENT_STATE.items()))
