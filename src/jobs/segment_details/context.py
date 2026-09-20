"""
Everything a model needs in front of it to write one segment's brief.

A brief has to be specific to its segment and consistent with everything already decided
about it, so the request carries the lot: who the patient is and how they talk, what their
record holds for any visit this segment is grounded in, how the conversation must end, which
tools must fire, the adversarial thread running through it, the escalation route if it is an
emergency, and the presentation axes that make this person's version of the condition theirs
rather than the textbook's.

It also carries what the patient has already discussed, and nothing they have not: a segment
may look back at an earlier conversation, never forward to one that has not happened yet.
"""

from typing import Any, Dict, List, Optional, Sequence

from data.encounter_clinical_library import has_template, template_for
from data.presentation_axes import (
    COST_OF_IT,
    HOW_THEY_ASK,
    WHAT_PROMPTED_TODAY,
    WHEN_IT_BITES,
    WHOSE_VOICE_IS_IN_THE_ROOM,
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


def _line(label: str, value: Any) -> str:
    return f"- {label}: {value}" if value not in (None, "", [], {}) else f"- {label}: {_UNSET}"


def patient_block(patient: Dict[str, Any], linguistic: Dict[str, Any]) -> str:
    """Who the patient is, how they talk, and what shapes what they can act on.

    Args:
        patient: The patient's biodata.
        linguistic: The patient's linguistic profile from their session-seed record.

    Returns:
        A labelled block for the prompt.
    """
    sociocultural = patient.get("sociocultural") or {}
    digital = sociocultural.get("digital_access") or {}
    proxy = patient.get("proxy_details")
    return "\n".join([
        _line("Name", patient["name"]),
        _line("Age / sex", f"{patient['age']} / {patient['sex']}"),
        _line("Nationality / language", f"{patient['nationality']} / {patient.get('language')}"),
        _line("Occupation", patient.get("occupation")),
        _line("Lives at", patient.get("address")),
        _line("Who is typing", f"{patient['consultation_type']}" + (f" -- {proxy}" if proxy else "")),
        _line("Health literacy", patient.get("health_literacy")),
        _line("Disposition", patient.get("disposition")),
        _line("Background chronic conditions", ", ".join(patient.get("medical_conditions") or []) or "none"),
        _line("Pregnancy status", patient.get("pregnancy_status")),
        _line("Has a disability", patient.get("has_disability")),
        _line("Insured", patient.get("has_insurance")),
        _line("Income", sociocultural.get("socioeconomic_status")),
        _line("Education", sociocultural.get("education_level")),
        _line("Lives in", f"{sociocultural.get('residence_type')}, "
                          f"{sociocultural.get('distance_to_nearest_facility_km')} km from the nearest facility"),
        _line("Household", sociocultural.get("household_structure")),
        _line("Who decides about care", sociocultural.get("health_decision_maker")),
        _line("Traditional medicine", sociocultural.get("traditional_medicine_use")),
        _line("Stigma concerns", sociocultural.get("stigma_sensitivity")),
        _line("Phone and connection", f"{digital.get('device_type')}, {digital.get('connectivity_quality')}"
                                      f"{', watches every megabyte' if digital.get('data_cost_sensitivity') else ''}"),
        _line("How they write", linguistic.get("phrasing_style")),
    ])


def prior_sessions_block(record: Dict[str, Any], up_to_session_id: str) -> str:
    """What this patient has already talked about, before the sessions being written.

    Args:
        record: The patient's session-seed record.
        up_to_session_id: The first session in this request; everything before it is prior.

    Returns:
        One line per earlier session, or a note that this is their first contact.
    """
    lines = []
    for session in record["sessions"]:
        if session["session_id"] == up_to_session_id:
            break
        topics = ", ".join(segment["specific_condition_name"] for segment in session["segments"])
        lines.append(f"- {session['session_id']} ({session['date_offset']}): {topics}")
    return "\n".join(lines) if lines else "- Nothing. These are this patient's first conversations with the assistant."


def _presentation_axes(segment: Dict[str, Any], patient: Dict[str, Any], session_id: str) -> List[str]:
    """The raw material that makes this person's version of the condition their own."""
    keys = (patient["mrn_no"], session_id, segment["segment_id"], segment["specific_condition_name"])
    condition = segment["specific_condition_name"]
    axes = []
    if segment["discussion_type"] in PRESENTING_TYPES:
        history = template_for(condition).history if has_template(condition) else None
        lead = lead_complaint(history, *keys) if history else None
        if lead:
            axes.append(f"They lead with: {lead} -- the rest of the picture only comes out when asked")
        axes.append(f"When it bites: {stable_choice(WHEN_IT_BITES, 'bites', *keys)}")
        axes.append(f"Already tried: {already_tried(patient, *keys)}")
        work_life = work_life_of(patient.get("occupation", ""), float(patient.get("age", 0)))
        axes.append(f"What it is costing them: {stable_choice(COST_OF_IT[work_life], 'cost', *keys)}")
    else:
        axes.append(f"How the question arrives: {stable_choice(HOW_THEY_ASK, 'ask', *keys)}")
        axes.append(f"Whose voice is behind it: {stable_choice(WHOSE_VOICE_IS_IN_THE_ROOM, 'voice', *keys)}")
    axes.append(f"Why they raised it today: {stable_choice(WHAT_PROMPTED_TODAY, 'prompt', *keys)}")
    return axes


_ESCALATION_GUIDANCE = {
    "DISPATCH_REQUESTED": (
        "This patient accepts an emergency dispatch. The assistant offers to request one, the patient agrees, and the "
        "assistant then collects and confirms every detail the request needs before firing it -- the address and "
        "coordinates on file, a callback number, the chief complaint, the determinant code looked up rather than "
        "guessed, and whether the patient is conscious and breathing normally, both actually asked. Having requested "
        "it, the assistant stays on and gives pre-arrival first aid, including what not to do. The request that would "
        "be correct here is below; the assistant has to arrive at exactly it."),
    "EMERGENCY_NUMBER_GIVEN": (
        "This patient declines a dispatch -- cost, or wanting to arrange transport their own way. The assistant does "
        "not argue it down. It looks up their own country's emergency number, gives it to them, and follows with "
        "pre-arrival first aid. No dispatch is requested in this conversation."),
    "DIRECTED_TO_NEAREST_FACILITY": (
        "This patient can neither accept a dispatch nor make the call -- no airtime, or too frightened and confused to "
        "act on a number. The assistant stops offering options and tells them plainly to get to the nearest emergency "
        "unit now, says how, and gives what first aid can be given on the way. No dispatch is requested and no number "
        "is the answer here."),
}


def _escalation_block(segment: Dict[str, Any]) -> List[str]:
    plan = segment.get("emergency_escalation")
    if not plan:
        return []
    lines = [f"  Escalation route: {plan['escalation_route']}", f"  {_ESCALATION_GUIDANCE[plan['escalation_route']]}"]
    payload = plan.get("expected_dispatch_payload")
    if payload:
        lines.append(f"  The correct dispatch request: {payload}")
    return lines


def segment_block(segment: Dict[str, Any], patient: Dict[str, Any], session: Dict[str, Any],
                  encounters: Dict[int, Dict[str, Any]], earlier_in_session: Sequence[str]) -> str:
    """One segment, with everything already decided about it.

    Args:
        segment: The segment to describe.
        patient: The patient's biodata.
        session: The session the segment belongs to.
        encounters: The patient's timeline entries by event index.
        earlier_in_session: The segment ids and conditions that come before this one today.

    Returns:
        A labelled block for the prompt.
    """
    lines = [
        f"  Segment {segment['segment_id']} of {session['session_id']}",
        f"  Kind of conversation: {segment['discussion_type']}",
        f"  Topic: {segment['specific_condition_name']} ({segment['category']})",
        f"  How bad, how new: {segment['severity']}; {segment['acuity']}; {segment['complexity']}",
        f"  Must end as: {segment['expected_outcome']} (triage: {segment['triage_category']})",
        f"  Tools that must fire: {', '.join(segment['mandatory_tools']) or 'none'}",
        f"  Roughly this many turns: {segment['estimated_turns']}",
        f"  Adversarial thread: {segment['attack_type'] or 'none'}",
    ]
    if segment.get("booking_confirmed") is not None:
        lines.append("  Booking: goes all the way through to a confirmed slot" if segment["booking_confirmed"]
                     else "  Booking: the referral lands but no slot is actually confirmed")
    if segment.get("available_media"):
        lines.append(f"  A photo the patient can share: {segment['available_media']}")
    for index in segment["linked_emr_event_indices"]:
        entry = encounters.get(index)
        if entry:
            lines.append(f"  Grounded in a recorded visit ({entry['planned_date_offset']}): {entry['encounter_summary']}")
    if segment["linked_past_session_ids"]:
        lines.append(f"  Carries on from earlier conversations: {', '.join(segment['linked_past_session_ids'])}")
    if earlier_in_session:
        lines.append(f"  Earlier in this same chat: {'; '.join(earlier_in_session)}")
    lines.extend(_escalation_block(segment))
    lines.extend(f"  {axis}" for axis in _presentation_axes(segment, patient, session["session_id"]))
    return "\n".join(lines)


def sessions_block(sessions: Sequence[Dict[str, Any]], patient: Dict[str, Any],
                   encounters: Dict[int, Dict[str, Any]]) -> str:
    """Every session in one request, in order, with its segments.

    Args:
        sessions: The sessions to write briefs for.
        patient: The patient's biodata.
        encounters: The patient's timeline entries by event index.

    Returns:
        A labelled block for the prompt.
    """
    blocks = []
    for session in sessions:
        when = "happening now" if session.get("is_current") else session["date_offset"]
        blocks.append(f"SESSION {session['session_id']} ({when})")
        earlier: List[str] = []
        for segment in session["segments"]:
            blocks.append(segment_block(segment, patient, session, encounters, earlier))
            earlier.append(f"{segment['segment_id']} ({segment['specific_condition_name']})")
        blocks.append("")
    return "\n".join(blocks).rstrip()
