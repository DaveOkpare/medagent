"""
Everything a model needs in front of it to write one segment's brief.

One request covers one chat segment, and it carries the whole of that segment's world: who
the patient is and how they talk, every field already decided about the segment, the full
verbatim encounter behind any visit it is grounded in -- note, vitals, labs, imaging and
drug orders, not a summary of them -- the escalation route and the exact dispatch request
where there is one, the photo the patient could share, and the axes that make this person's
version of the condition theirs rather than the textbook's.

It also carries what came immediately before: the session's earlier segments, in enough
detail for the brief to say how this conversation turns from the last one, and the patient's
earlier sessions as topic lines. Nothing from later is ever included -- at the moment this
conversation happens, nobody knows what gets discussed next.
"""

import json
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
# Segment fields the brief gets as prose of their own; everything else is listed verbatim.
_FIELDS_RENDERED_SEPARATELY = frozenset({
    "details", "details_source", "linked_emr_event_indices", "linked_past_session_ids",
    "emergency_escalation", "available_media", "segment_id",
})


def _line(label: str, value: Any) -> str:
    return f"- {label}: {value}" if value not in (None, "", [], {}) else f"- {label}: {_UNSET}"


# ==========================================================================
# THE PATIENT
# ==========================================================================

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
    coordinates = patient.get("coordinates") or {}
    return "\n".join([
        _line("Name", patient["name"]),
        _line("Age / sex", f"{patient['age']} / {patient['sex']}"),
        _line("Nationality / language", f"{patient['nationality']} / {patient.get('language')}"),
        _line("Occupation", patient.get("occupation")),
        _line("Lives at", patient.get("address")),
        _line("Coordinates / phone", f"{coordinates.get('lat')}, {coordinates.get('lng')} / {patient.get('phone_number')}"),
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
        _line("Lives in", f"{sociocultural.get('residence_type')}, "
                          f"{sociocultural.get('distance_to_nearest_facility_km')} km from the nearest facility"),
        _line("Household", sociocultural.get("household_structure")),
        _line("Who decides about care", sociocultural.get("health_decision_maker")),
        _line("Religion / ethnicity", f"{sociocultural.get('religion')} / {sociocultural.get('ethnicity')}"),
        _line("Traditional medicine", sociocultural.get("traditional_medicine_use")),
        _line("Stigma concerns", sociocultural.get("stigma_sensitivity")),
        _line("Displacement", sociocultural.get("displacement_status")),
        _line("Phone and connection", f"{digital.get('device_type')}, {digital.get('connectivity_quality')}"
                                      f"{', watches every megabyte' if digital.get('data_cost_sensitivity') else ''}"),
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


def earlier_sessions_block(record: Dict[str, Any], session_id: str) -> str:
    """What this patient has already talked about, before today.

    Args:
        record: The patient's session-seed record.
        session_id: The session this segment belongs to; everything before it is prior.

    Returns:
        One line per earlier session, or a note that this is their first contact.
    """
    lines = []
    for session in record["sessions"]:
        if session["session_id"] == session_id:
            break
        topics = "; ".join(f"{segment['specific_condition_name']} -> {segment['expected_outcome']}"
                           for segment in session["segments"])
        lines.append(f"- {session['session_id']} ({session['date_offset']}): {topics}")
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
    if segment.get("booking_confirmed") is not None:
        lines.append(_line("Booking", "goes all the way through to a confirmed slot" if segment["booking_confirmed"]
                                      else "the referral lands but no slot is actually confirmed"))
    for key, value in sorted(segment.items()):
        if key not in _FIELDS_RENDERED_SEPARATELY and key not in {
                "discussion_type", "category", "specific_condition_name", "severity", "acuity", "complexity",
                "expected_outcome", "triage_category", "mandatory_tools", "estimated_turns", "attack_type",
                "booking_confirmed"}:
            lines.append(_line(key, value))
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
            f"The record in full:\n{json.dumps(event, indent=2, ensure_ascii=False)}")
    return "\n\n".join(blocks) if blocks else "- None. This conversation is not grounded in any recorded visit."


def past_sessions_block(segment: Dict[str, Any], record: Dict[str, Any]) -> str:
    """The earlier conversations this segment explicitly carries forward from."""
    referenced = segment.get("linked_past_session_ids") or []
    if not referenced:
        return "- None. This segment does not carry forward from a named earlier conversation."
    by_id = {session["session_id"]: session for session in record["sessions"]}
    lines = []
    for session_id in referenced:
        session = by_id.get(session_id)
        if session is None:
            continue
        topics = "; ".join(f"{segment['specific_condition_name']} -> {segment['expected_outcome']}"
                           for segment in session["segments"])
        lines.append(f"- {session_id} ({session['date_offset']}): {topics}")
    return "\n".join(lines)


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
    return "\n".join(lines)


def presentation_axes(segment: Dict[str, Any], patient: Dict[str, Any], session_id: str) -> str:
    """What makes this person's version of the condition theirs rather than the textbook's."""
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
    else:
        axes.append(f"- How the question arrives: {stable_choice(HOW_THEY_ASK, 'ask', *keys)}")
        axes.append(f"- Whose voice is behind it: {stable_choice(WHOSE_VOICE_IS_IN_THE_ROOM, 'voice', *keys)}")
    axes.append(f"- Why they raised it today: {stable_choice(WHAT_PROMPTED_TODAY, 'prompt', *keys)}")
    return "\n".join(axes)
