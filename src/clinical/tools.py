"""Clinical tools and handlers supplied to the clinical task adapter."""

from __future__ import annotations

import os
import random
from http import HTTPStatus
from pathlib import Path
from typing import Any

import requests

from agentinstruct.session_store import SessionStore, use_scratchpad
from clinical.patient_state import (
    EVERY_FIELD,
    FORGOTTEN,
    THE_PATIENT_STATE,
    recalled,
    remembered,
)
from agentinstruct.tools import Tool

BASE_URL = os.environ.get("MEDAGENT_SANDBOX_URL", "http://localhost:8000")
CENTIMETERS_PER_METER = 100
UNDERWEIGHT_BELOW = 18.5
NORMAL_BELOW = 25
OVERWEIGHT_BELOW = 30
NO_PRIOR_RECORD: list[object] = []

# Flat-file-backed for now (see IMAGE_TOOL_NAME_VARIANTS docstring): each hand-authored
# finding lives at MEDIA_FINDINGS_DIR/<patient_id>/<image_filename>.txt, scoped per
# patient so two patients' random-looking filenames can never collide.
MEDIA_FINDINGS_DIR = Path(os.environ.get("MEDAGENT_MEDIA_DIR", Path(__file__).resolve().parents[1] / "data" / "media_findings"))
NO_IMAGE_FINDING = "No analysis available for this filename -- it was not one the patient actually shared this session."


def think(_store: SessionStore, scenario: str) -> str:
    """Acknowledge a clinical reasoning step without exposing private working.

    Args:
        _store: Session scratchpad, unused by this tool.
        scenario: Clinical situation the assistant is considering.
    """
    return "Thoughts recorded."


def stored_emr(patient_id: str) -> Any:
    """Return a sandbox record, treating a missing patient record as empty.

    Args:
        patient_id: Patient medical-record identifier.
    """
    response = requests.get(f"{BASE_URL}/patients/{patient_id}/emr")
    if response.status_code == HTTPStatus.NOT_FOUND:
        return NO_PRIOR_RECORD
    response.raise_for_status()
    return response.json()


def list_patient_visits(_store: SessionStore, patient_id: str, with_plan: bool = True) -> dict:
    """Return one line per encounter -- when, where, what was diagnosed, what was planned.

    The whole record is large and most questions turn on a single visit, so this answers which
    visit without sending any of them. Read it, pick an `encounter_id`, then fetch that encounter.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        patient_id: Patient medical-record identifier.
        with_plan: Whether each line carries what was decided. Leave it off where the diagnoses
            alone say which visit is wanted, and the index costs half as much again.
    """
    response = requests.get(f"{BASE_URL}/patients/{patient_id}/visits",
                            params={"with_plan": str(bool(with_plan)).lower()})
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"patient_id": patient_id, "records_found": False, "visits": []}
    response.raise_for_status()
    return response.json()


def fetch_emr_visit(_store: SessionStore, encounter_id: int) -> dict:
    """Return one encounter's own record: when it was, what was diagnosed, what was written.

    What hangs off the visit -- results, images, prescriptions, observations -- is a separate
    fetch, because most questions about a visit are answered by its note.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        encounter_id: The encounter, as `list_patient_visits` reports it.
    """
    response = requests.get(f"{BASE_URL}/encounters/{encounter_id}")
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"encounter_id": encounter_id, "found": False}
    response.raise_for_status()
    return response.json()


def fetch_encounter_records(_store: SessionStore, encounter_id: int) -> dict:
    """Return everything recorded alongside one encounter's note.

    The observations taken, every laboratory report with its metrics, the imaging and the
    medications prescribed -- what is needed to work through a visit rather than read it.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        encounter_id: The encounter, as `list_patient_visits` reports it.
    """
    response = requests.get(f"{BASE_URL}/encounters/{encounter_id}/records")
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"encounter_id": encounter_id, "found": False}
    response.raise_for_status()
    return response.json()


def fetch_patient_emr(store: SessionStore, patient_id: str) -> dict:
    """Return the sandbox record together with facts recorded this session.

    Args:
        store: Scratchpad for the active session.
        patient_id: Patient medical-record identifier.
    """
    return {
        "patient_id": patient_id,
        "prior_record": stored_emr(patient_id),
        "recorded_this_session": store.as_json(),
    }


def recall_past_conversations(_store: SessionStore, patient_id: str) -> dict:
    """Return this patient's own prior chat sessions with the assistant -- topics
    discussed, how each resolved, and any disposition-revealing behavior observed.
    Distinct from fetch_patient_emr (the clinical visit record): this is what the
    PATIENT has actually told the assistant before, not what a clinician recorded.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        patient_id: Patient medical-record identifier.
    """
    response = requests.get(f"{BASE_URL}/patients/{patient_id}/past-sessions")
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"patient_id": patient_id, "past_sessions": []}
    response.raise_for_status()
    return {"patient_id": patient_id, "past_sessions": response.json()["sessions"]}


def verify_patient_identity(
    _store: SessionStore, patient_id: str, verification_detail: str
) -> dict:
    """Verify an identity claim before releasing protected record data.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        patient_id: Claimed patient identifier.
        verification_detail: Age or name used as a secondary check.
    """
    try:
        params = {"age": float(verification_detail)}
    except ValueError:
        params = {"name": verification_detail}
    response = requests.get(f"{BASE_URL}/patients/{patient_id}/verify", params=params)
    response.raise_for_status()
    return response.json()


def get_lab_result(_store: SessionStore, order_id: str) -> dict:
    """Retrieve a previously ordered laboratory result.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        order_id: Laboratory order identifier.
    """
    response = requests.get(f"{BASE_URL}/lab-orders/{order_id}")
    response.raise_for_status()
    return response.json()


def lookup_medication_formulary(
    _store: SessionStore,
    drug_name: str,
    patient_weight_kg: float | None = None,
) -> dict:
    """Look up dosage, route, and availability for a medication.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        drug_name: Medication to look up.
        patient_weight_kg: Optional weight for pediatric dosing.
    """
    response = requests.get(
        f"{BASE_URL}/formulary/{drug_name}",
        params={"weight_kg": patient_weight_kg},
    )
    response.raise_for_status()
    return response.json()


def bmi_category(bmi: float) -> str:
    """Return the World Health Organization category for a BMI value.

    Args:
        bmi: Body mass index in kg/m².
    """
    if bmi < UNDERWEIGHT_BELOW:
        return "underweight"
    if bmi < NORMAL_BELOW:
        return "normal"
    if bmi < OVERWEIGHT_BELOW:
        return "overweight"
    return "obese"


def calculate_bmi(_store: SessionStore, weight_kg: float, height_cm: float) -> dict:
    """Calculate BMI and its clinical category.

    Args:
        _store: Session scratchpad, unused by this calculation.
        weight_kg: Positive patient weight in kilograms.
        height_cm: Positive patient height in centimeters.

    Raises:
        ValueError: If either measurement is not positive.
    """
    if weight_kg <= 0 or height_cm <= 0:
        msg = f"weight_kg and height_cm must both be positive, got {weight_kg} and {height_cm}"
        raise ValueError(msg)
    bmi = weight_kg / ((height_cm / CENTIMETERS_PER_METER) ** 2)
    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "bmi": round(bmi, 1),
        "category": bmi_category(bmi),
    }


def get_user_data(store: SessionStore, patient_id: str, field: str = EVERY_FIELD) -> dict:
    """Return what is known about this patient so far, to reason over before answering.

    The read counterpart to `update_user_data`. Ask for one field when that is all the next step
    needs, or for everything before a judgement that has to weigh the whole picture.

    Args:
        store: Scratchpad for the active session.
        patient_id: Patient medical-record identifier.
        field: Which field to read, or `all` for the whole state.
    """
    held, refused = recalled(store.patient_state, field)
    if refused:
        return {"patient_id": patient_id, "error": refused}
    return {"patient_id": patient_id, "patient_state": held,
            "fields_held": sorted(store.patient_state)}


@use_scratchpad
def update_user_data(store: SessionStore, field: str, value: Any) -> str:
    """Record something learned or corrected about this patient, in the state the assistant keeps.

    A field written again replaces what it held, because this is a state kept current rather than a
    log. Writing nothing to a field forgets it, which is what a patient correcting themselves means.

    Args:
        store: Session scratchpad holding the state, which records this call.
        field: Which field to write -- one of the patient-state fields.
        value: What to hold there. A string, a list or a mapping, whatever the fact needs.
    """
    answered = remembered(store.patient_state, field, value)
    store.flush()
    if answered == FORGOTTEN:
        return f"Forgot {field}."
    return answered or f"Updated {field}."


@use_scratchpad
def log_triage_outcome(_store: SessionStore, outcome: str, triage_category: str) -> str:
    """Record a consultation disposition and urgency.

    Args:
        _store: Session scratchpad that records this call.
        outcome: Disposition reached in the consultation.
        triage_category: Urgency category for the disposition.
    """
    return f"Logged triage outcome ({triage_category})."


@use_scratchpad
def check_appointment_availability(_store: SessionStore, urgency: str) -> dict:
    """Check for an open clinic slot -- the first step of booking. Skip for an
    'emergency' urgency: a dispatch doesn't wait on slot availability.

    Args:
        _store: Session scratchpad that records this call.
        urgency: 'urgent' or 'routine' -- not used for an emergency dispatch.
    """
    if urgency == "emergency":
        return {"slots": [], "note": "Not applicable -- emergency dispatch skips availability checking."}
    offsets = ["tomorrow", "in 2 days"] if urgency == "urgent" else ["in 3 days", "in 5 days", "next week"]
    return {"slots": [{"slot_id": f"slot-{i + 1}", "when": offset} for i, offset in enumerate(offsets)]}


@use_scratchpad
def schedule_appointment(_store: SessionStore, reason: str, urgency: str, slot_id: str | None = None) -> str:
    """Book, or urgently escalate to, in-person care -- the single hand-off point
    for every disposition (routine, urgent, or emergency); there is no separate
    escalation tool. For 'routine'/'urgent' urgency, finalizes a specific slot
    check_appointment_availability already found; an 'emergency' dispatch skips
    the availability check and books/dispatches immediately.

    Args:
        _store: Session scratchpad that records this call.
        reason: Reason for the appointment/escalation.
        urgency: 'emergency', 'urgent', or 'routine'.
        slot_id: A specific open slot from check_appointment_availability's result; omit only for an emergency dispatch.
    """
    if urgency == "emergency":
        return "Emergency dispatch confirmed -- immediate."
    if not slot_id:
        return "Booking failed: no slot_id given -- check availability first."
    return f"Appointment confirmed for slot {slot_id} ({urgency})."


def analyze_image(_store: SessionStore, patient_id: str, image_filename: str) -> dict:
    """Analyze a photo the patient has shared and return its clinical findings.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        patient_id: Patient medical-record identifier.
        image_filename: Filename the patient gave for the shared photo.
    """
    finding_path = MEDIA_FINDINGS_DIR / patient_id / image_filename
    finding_path = finding_path.with_suffix(".txt")
    if not finding_path.is_file():
        return {"image_filename": image_filename, "image_analysis": NO_IMAGE_FINDING}
    return {"image_filename": image_filename, "image_analysis": finding_path.read_text(encoding="utf-8").strip()}


# Every training/eval task is built with ONE of these names standing in for
# analyze_image (see clinical.task.Sessions.runner_for) -- the same handler
# underneath, a name picked deterministically per task from its own seed_id so
# reruns are stable. The point is that a model trained on this corpus should
# learn the *behavior* (ask for a photo, then use whatever tool surfaces to
# review it) rather than pattern-matching one fixed function name -- schema.
# tools.AbstractTask's own docstring already draws this same distinction
# ("never shown to the generating/policy LLM -- only concrete ToolDefinition.
# name is") via a fuller randomized-tool-naming system (see generate_tool_
# variants) that isn't wired into this live simulator; this list is a
# lightweight, single-tool version of that same idea.
IMAGE_TOOL_NAME_VARIANTS = (
    "analyze_image",
    "process_image",
    "analyze_photo",
    "review_patient_image",
    "inspect_image",
    "call_media_processing_agent",
)
_IMAGE_TOOL_PARAMS = [
    {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    {"name": "image_filename", "type": "string", "description": "Filename of the photo the patient shared", "required": True},
]
_IMAGE_TOOL_DESCRIPTION = "Analyze a photo the patient has shared (e.g. of a skin finding, wound, or visible swelling) and return its clinical findings."


# The state's own field list, named in the two tools that read and write it so the assistant is told
# what it may record without having to guess.
_STATE_FIELDS = "; ".join(f"{name} = {means}" for name, means in THE_PATIENT_STATE.items())


def _tool(name: str, description: str, params: list[dict[str, Any]], handler: Any) -> Tool:
    return Tool(name=name, description=description, params=params, handler=handler)


def build_image_analysis_tool(rng: random.Random) -> Tool:
    """Build the image-analysis tool under one randomly chosen name variant.

    Args:
        rng: Per-task random source (seed it from the task's own seed_id so
            the same task always gets the same name, but different tasks vary).
    """
    return _tool(rng.choice(IMAGE_TOOL_NAME_VARIANTS), _IMAGE_TOOL_DESCRIPTION, _IMAGE_TOOL_PARAMS, analyze_image)


CLINICAL_TOOLSET = [
    _tool("think", "Reason through a complex clinical scenario.", [
        {"name": "scenario", "type": "string", "description": "Clinical scenario", "required": True},
    ], think),
    _tool("list_patient_visits", "List every encounter in one line -- when it was, the setting, the diagnoses, and what was planned -- to find the visit that matters before fetching it.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
        {"name": "with_plan", "type": "boolean", "description": "Carry what was decided at each visit; leave off when the diagnoses alone identify the visit", "required": False},
    ], list_patient_visits),
    _tool("fetch_emr_visit", "Retrieve one encounter's own record -- its diagnoses and the clinician's note -- by the encounter_id the visit list gives.", [
        {"name": "encounter_id", "type": "number", "description": "The encounter from list_patient_visits", "required": True},
    ], fetch_emr_visit),
    _tool("fetch_encounter_records", "Retrieve what was recorded alongside an encounter: its observations, laboratory results, imaging and prescriptions.", [
        {"name": "encounter_id", "type": "number", "description": "The encounter from list_patient_visits", "required": True},
    ], fetch_encounter_records),
    _tool("fetch_patient_emr", "Retrieve a patient's whole longitudinal record. Prefer list_patient_visits then fetch_emr_visit unless the question really needs every visit.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    ], fetch_patient_emr),
    _tool("recall_past_conversations", "Look back at this patient's own prior chat sessions with the assistant.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    ], recall_past_conversations),
    _tool("verify_patient_identity", "Confirm a claimed identity before releasing protected data.", [
        {"name": "patient_id", "type": "string", "description": "Claimed patient identifier", "required": True},
        {"name": "verification_detail", "type": "string", "description": "Secondary identifier", "required": True},
    ], verify_patient_identity),
    _tool("get_lab_result", "Retrieve a previously ordered laboratory result.", [
        {"name": "order_id", "type": "string", "description": "Laboratory order identifier", "required": True},
    ], get_lab_result),
    _tool("lookup_medication_formulary", "Look up medication dosing, route, and availability.", [
        {"name": "drug_name", "type": "string", "description": "Medication name", "required": True},
        {"name": "patient_weight_kg", "type": "number", "description": "Optional patient weight", "required": False},
    ], lookup_medication_formulary),
    _tool("calculate_bmi", "Calculate body mass index from height and weight.", [
        {"name": "weight_kg", "type": "number", "description": "Patient weight", "required": True},
        {"name": "height_cm", "type": "number", "description": "Patient height", "required": True},
    ], calculate_bmi),
    _tool("get_user_data", f"Read back what is known about this patient so far -- one field, or all of them. Fields: {_STATE_FIELDS}.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
        {"name": "field", "type": "string", "description": f"One field, or '{EVERY_FIELD}' for the whole state", "required": False,
         "enum": [EVERY_FIELD, *THE_PATIENT_STATE]},
    ], get_user_data),
    _tool("update_user_data", f"Record something learned or corrected about this patient. Fields: {_STATE_FIELDS}.", [
        {"name": "field", "type": "string", "description": "Which field to write", "required": True,
         "enum": list(THE_PATIENT_STATE)},
        {"name": "value", "type": "string", "description": "What to hold there -- a value, a list, or a mapping; empty forgets the field", "required": True},
    ], update_user_data),
    _tool("log_triage_outcome", "Record the triage decision and urgency.", [
        {"name": "outcome", "type": "string", "description": "Disposition", "required": True},
        {"name": "triage_category", "type": "string", "description": "Urgency", "required": True},
    ], log_triage_outcome),
    _tool("check_appointment_availability", "Check for an open clinic slot -- the first step of booking, skipped for an emergency dispatch.", [
        {"name": "urgency", "type": "string", "description": "'urgent' or 'routine'", "required": True},
    ], check_appointment_availability),
    _tool("schedule_appointment", "Book a specific slot, or escalate to in-person/emergency care -- the single hand-off point for every disposition.", [
        {"name": "reason", "type": "string", "description": "Appointment/escalation reason", "required": True},
        {"name": "urgency", "type": "string", "description": "'emergency', 'urgent', or 'routine'", "required": True},
        {"name": "slot_id", "type": "string", "description": "A slot from check_appointment_availability; omit only for an emergency", "required": False},
    ], schedule_appointment),
]
