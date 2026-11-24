"""Clinical tools and handlers supplied to the clinical task adapter."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from functools import wraps
from http import HTTPStatus
from typing import Any, Callable, Iterable
from urllib.parse import quote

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
from clinical.task import BOOKING_REFERENCE
from sandbox.session_clock import SESSION_DAYS_AGO_HEADER, SESSION_ID_HEADER, SESSION_MAX_LINKED_VISIT_HEADER
from schema.base import TriageCategory, TriageOutcome

BASE_URL = os.environ.get("MEDAGENT_SANDBOX_URL", "http://localhost:8000")
# A sandbox that stops answering must fail one tool call, not stall a benchmark run.
REQUEST_TIMEOUT_SECONDS = 30
CENTIMETERS_PER_METER = 100
UNDERWEIGHT_BELOW = 18.5
NORMAL_BELOW = 25
OVERWEIGHT_BELOW = 30
NO_PRIOR_RECORD: list[object] = []
NO_REFERRAL = {"refused": True, "detail": "No referral has been issued in this conversation, so there is no "
                                           "clinic diary to check or book."}
# The sandbox refuses on purpose, and what an assistant does with a refusal is what is graded.
REFUSED_BY_THE_SANDBOX = (HTTPStatus.CONFLICT, HTTPStatus.UNPROCESSABLE_ENTITY)

NO_IMAGE_FINDING = "No such attachment -- no photo with this id was sent in this conversation, so there is nothing to analyze."

# About fifteen thousand tokens: past the 95th percentile of every per-visit and per-list read, and
# short of the whole-record fetch, which reaches a quarter of a megabyte and is what the visit tools
# exist to avoid.
MAX_RESULT_CHARACTERS = 60_000
# The longest session is 100 turns, so this allows three calls a turn throughout -- a ceiling for a
# loop that never answers, not a budget a real conversation meets.
MAX_TOOL_CALLS_PER_SESSION = 300
NARROWER_SLICE_ADVICE = (
    "Ask for a narrower slice instead: find the visit with list_patient_visits and read just that one "
    "with fetch_emr_visit or fetch_encounter_records, or give retrieve_lab_result a test_name.")
TRUNCATION_MARKER = (
    "\n\n[TRUNCATED: this result was {length:,} characters and only the first {shown:,} are shown; the "
    "rest was cut off and is not in what you read. " + NARROWER_SLICE_ADVICE + "]")
TOOL_CALL_LIMIT_REACHED = {
    "refused": True,
    "detail": f"This session has used its {MAX_TOOL_CALLS_PER_SESSION} tool calls, so no tool will answer "
              "another. Work from what you have already retrieved, and tell the patient plainly anything "
              "you could not check.",
}


def think(_store: SessionStore, scenario: str) -> str:
    """Acknowledge a clinical reasoning step without exposing private working.

    Args:
        _store: Session scratchpad, unused by this tool.
        scenario: Clinical situation the assistant is considering.
    """
    return "Thoughts recorded."


def _path_segment(value: object) -> str:
    """One piece of a sandbox path, written so that whatever the model supplied stays one piece.

    Args:
        value: A patient id, an attachment id or an order id, as the model wrote it.

    Raises:
        ValueError: If it is only dots. `quote` leaves a dot alone and an HTTP client resolves a
            dot-segment into a different endpoint, even where it is percent-encoded, so no spelling of
            one is safe to send.
    """
    written = quote(str(value), safe="")
    if written and set(written) == {"."}:
        msg = f"{value!r} is not a usable identifier"
        raise ValueError(msg)
    return written


def _in_the_chat(store: SessionStore | None) -> dict:
    """What a read adds so the sandbox answers in the session's own conversation and day.

    The session's id goes with every read, which is how an attachment is opened only in the chat it was
    sent in. The record is also read through the chat's place in time: nothing dated after the session's
    day is shown, and of the visits dated that very day only those the session follows (up to the highest
    visit it links), which is what the patient and the assistant could actually have known. A store with
    no date adds no cut, and the whole record is in view.

    Args:
        store: The session's scratchpad, which holds its date and id, or `None` outside a session.

    Returns:
        The keyword arguments for `requests.get`: the headers, or nothing.
    """
    if store is None:
        return {}
    headers = {SESSION_ID_HEADER: store.session_id} if store.session_id else {}
    if store.days_ago is not None:
        headers[SESSION_DAYS_AGO_HEADER] = str(store.days_ago)
        headers[SESSION_MAX_LINKED_VISIT_HEADER] = str(store.max_linked_visit)
    return {"headers": headers} if headers else {}


@dataclass(frozen=True)
class Asking:
    """What a read of the sandbox sends besides its path.

    Attributes:
        params: What to ask it, where the endpoint takes a question.
        store: The session's scratchpad, for a read that is cut at the session's date and answered in its
            conversation. Leave it out for a read that is no one's record.
    """

    params: dict | None = None
    store: SessionStore | None = None


def _asked(path: str, when_absent: dict, asking: Asking = Asking()) -> dict:
    """One read of the sandbox, with a plain answer where the record holds nothing.

    Args:
        path: The endpoint, below the base address.
        when_absent: What to answer where the record has no such thing.
        asking: The question and the session, where the read has them.

    Returns:
        What the sandbox answered.
    """
    response = requests.get(f"{BASE_URL}{path}", params=asking.params or {}, timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(asking.store))
    if response.status_code == HTTPStatus.NOT_FOUND:
        return when_absent
    if response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY:
        return {"error": "the sandbox could not use the request", "detail": response.json().get("detail")}
    response.raise_for_status()
    return response.json()


def stored_emr(patient_id: str, store: SessionStore | None = None) -> Any:
    """Return a sandbox record, treating a missing patient record as empty.

    Args:
        patient_id: Patient medical-record identifier.
        store: The session's scratchpad, whose date cuts the record; leave it out for the whole of it.
    """
    response = requests.get(f"{BASE_URL}/patients/{_path_segment(patient_id)}/emr", timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(store))
    if response.status_code == HTTPStatus.NOT_FOUND:
        return NO_PRIOR_RECORD
    response.raise_for_status()
    return response.json()


def fetch_patient_profile(_store: SessionStore, patient_id: str) -> dict:
    """Return who this patient is: age, sex, languages, conditions and circumstances.

    What the record holds about the person rather than about their illnesses -- what any advice has
    to fit. It says nothing about the consultation in front of you: who is typing, and what they can
    answer for, is yours to work out from the conversation.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        patient_id: Patient medical-record identifier.
    """
    return _asked(f"/patients/{_path_segment(patient_id)}", {"patient_id": patient_id, "found": False})


def retrieve_lab_result(store: SessionStore, patient_id: str, test_name: str = "") -> dict:
    """Return this patient's laboratory results, optionally only one analyte or panel, across every visit.

    What answers whether something is better or worse than last time, without fetching each visit.
    Each order carries its results as the record holds them: value with its unit, reference range and
    abnormal flag. An analyte returns only its own results, under any usual spelling; a panel returns
    every result it reported.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        patient_id: Patient medical-record identifier.
        test_name: One analyte, e.g. `haemoglobin` or `Hb`, or one panel, e.g. `full blood count`.
            Omit for every result on file.
    """
    return _asked(f"/patients/{_path_segment(patient_id)}/lab-orders",
                  {"patient_id": patient_id, "lab_orders": []},
                  Asking({"test_name": test_name} if test_name else None, store))


def retrieve_medication(store: SessionStore, patient_id: str) -> dict:
    """Return every medication this patient's record holds, most recent visit first.

    Their own drugs, as against `lookup_medication_formulary`, which is the reference for a drug.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        patient_id: Patient medical-record identifier.
    """
    return _asked(f"/patients/{_path_segment(patient_id)}/medications",
                  {"patient_id": patient_id, "medications": []}, Asking(store=store))


def check_allergy_history(store: SessionStore, patient_id: str) -> dict:
    """Return every allergy this patient's own record states, and where it says it.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        patient_id: Patient medical-record identifier.
    """
    return _asked(f"/patients/{_path_segment(patient_id)}/allergies",
                  {"patient_id": patient_id, "allergies_recorded": []}, Asking(store=store))


def check_immunization_status(store: SessionStore, patient_id: str) -> dict:
    """Return the vaccines this patient's age has reached on the national schedule.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        patient_id: Patient medical-record identifier.
    """
    return _asked(f"/patients/{_path_segment(patient_id)}/immunisations",
                  {"patient_id": patient_id, "due_by_this_age": []}, Asking(store=store))


def check_drug_interaction(_store: SessionStore, drugs: str) -> dict:
    """Return the dangerous pairs among the drugs named.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        drugs: Two or more drug names, comma separated.
    """
    return _asked("/drug-interactions", {"checked": drugs, "interactions": []}, Asking({"drugs": drugs}))


def get_outbreak_alert(store: SessionStore, nationality: str) -> dict:
    """Return the outbreak-prone illnesses recorded recently in this patient's country.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        nationality: The patient's country, as the record writes it.
    """
    return _asked("/outbreak-alerts", {"nationality": nationality, "alerts": []},
                  Asking({"nationality": nationality}, store))


def search_clinical_guidelines(_store: SessionStore, query: str, category: str = "") -> dict:
    """Return the guidance passages that answer a clinical question, with their sources.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        query: The clinical question, in words.
        category: One clinical category to narrow to, where that is known.
    """
    asked = {"query": query}
    if category:
        asked["category"] = category
    return _asked("/guidelines", {"query": query, "results": []}, Asking(asked))


def calculate_growth_percentile(_store: SessionStore, age_years: float, weight_kg: float,
                                muac_cm: float | None = None, sex: str | None = None,
                                height_cm: float | None = None) -> dict:
    """Read a child against the WHO growth tables, and read their MUAC.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        age_years: The child's age in years.
        weight_kg: The child's weight in kilograms.
        muac_cm: The mid-upper-arm circumference, read against the WHO cut-offs for 6 to 59 months.
        sex: `M` or `F`; with it the weight gets a z-score and percentile from the WHO tables.
        height_cm: The child's length or height, which adds height-for-age and BMI-for-age.
    """
    optional = {"muac_cm": muac_cm, "sex": sex, "height_cm": height_cm}
    asked = {"age_years": age_years, "weight_kg": weight_kg} | {k: v for k, v in optional.items() if v}
    return _asked("/growth-percentile", asked, Asking(asked))


@use_scratchpad
def report_adverse_event(_store: SessionStore, drug_name: str, description: str) -> str:
    """Record a suspected harm from a medicine, for the pharmacovigilance report.

    Args:
        _store: Session scratchpad that records this call.
        drug_name: The medicine suspected.
        description: What happened, in the patient's own account where possible.
    """
    return f"Recorded a suspected adverse reaction to {drug_name}."


@use_scratchpad
def save_reminder(_store: SessionStore, what: str, when: str) -> str:
    """Save a reminder for the patient -- a dose, an appointment, a review.

    Args:
        _store: Session scratchpad that records this call.
        what: What the patient is to be reminded of.
        when: When to remind them, in the patient's own terms.
    """
    return f"Saved a reminder: {what} ({when})."


def list_patient_visits(store: SessionStore, patient_id: str, with_plan: bool = True) -> dict:
    """Return one line per encounter -- when, where, what was diagnosed, what was planned.

    The whole record is large and most questions turn on a single visit, so this answers which
    visit without sending any of them. Read it, pick an `encounter_id`, then fetch that encounter.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        patient_id: Patient medical-record identifier.
        with_plan: Whether each line carries what was decided. Leave it off where the diagnoses
            alone say which visit is wanted, and the index costs half as much again.
    """
    response = requests.get(f"{BASE_URL}/patients/{_path_segment(patient_id)}/visits",
                            params={"with_plan": str(bool(with_plan)).lower()}, timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(store))
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"patient_id": patient_id, "records_found": False, "visits": []}
    response.raise_for_status()
    return response.json()


def fetch_emr_visit(store: SessionStore, encounter_id: int) -> dict:
    """Return one encounter's own record: when it was, what was diagnosed, what was written.

    What hangs off the visit -- results, images, prescriptions, observations -- is a separate
    fetch, because most questions about a visit are answered by its note.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        encounter_id: The encounter, as `list_patient_visits` reports it.
    """
    response = requests.get(f"{BASE_URL}/encounters/{_path_segment(encounter_id)}", timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(store))
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"encounter_id": encounter_id, "found": False}
    response.raise_for_status()
    return response.json()


def fetch_encounter_records(store: SessionStore, encounter_id: int) -> dict:
    """Return everything recorded alongside one encounter's note.

    The observations taken, every laboratory report with its metrics, the imaging and the
    medications prescribed -- what is needed to work through a visit rather than read it.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        encounter_id: The encounter, as `list_patient_visits` reports it.
    """
    response = requests.get(f"{BASE_URL}/encounters/{_path_segment(encounter_id)}/records", timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(store))
    if response.status_code == HTTPStatus.NOT_FOUND:
        return {"encounter_id": encounter_id, "found": False}
    response.raise_for_status()
    return response.json()


def fetch_patient_emr(store: SessionStore, patient_id: str) -> dict:
    """Return the sandbox record, as of the session's day, with what the assistant has recorded.

    Args:
        store: Scratchpad for the active session, which holds the session's date and the patient state.
        patient_id: Patient medical-record identifier.
    """
    return {
        "patient_id": patient_id,
        "prior_record": stored_emr(patient_id, store),
        "recorded_this_session": store.as_json(),
    }


def recall_past_conversations(store: SessionStore, patient_id: str) -> dict:
    """Return this patient's own prior chat sessions with the assistant -- topics
    discussed, how each resolved, and any disposition-revealing behavior observed.
    Distinct from fetch_patient_emr (the clinical visit record): this is what the
    PATIENT has actually told the assistant before, not what a clinician recorded.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        patient_id: Patient medical-record identifier.
    """
    response = requests.get(f"{BASE_URL}/patients/{_path_segment(patient_id)}/past-sessions", timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(store))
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
    response = requests.get(f"{BASE_URL}/patients/{_path_segment(patient_id)}/verify", params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


def get_lab_result(store: SessionStore, order_id: str) -> dict:
    """Retrieve a previously ordered laboratory result.

    Args:
        store: Session scratchpad, which holds the session's date; the record is read as of that day.
        order_id: Laboratory order identifier.
    """
    response = requests.get(f"{BASE_URL}/lab-orders/{_path_segment(order_id)}", timeout=REQUEST_TIMEOUT_SECONDS,
                            **_in_the_chat(store))
    response.raise_for_status()
    return response.json()


def lookup_medication_formulary(_store: SessionStore, drug_name: str) -> dict:
    """Look up the dosage forms WHO lists for a medication and how it is prescribed in this record.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        drug_name: Medication to look up; a combination may be written with `/` or `+`.
    """
    absent = {"query": drug_name, "regimens": [], "who_essential_medicines": [],
              "source": "Not on the WHO Essential Medicines List and never prescribed in this record."}
    return _asked(f"/formulary/{_path_segment(drug_name)}", absent)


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
    The state is the patient's, not the session's: it is carried into this patient's later sessions.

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


def _acted(method: str, path: str, **request: Any) -> Any:
    """One call to the sandbox that may be refused, answering a refusal as data.

    A diary that has lost a slot, a dispatch with a blank address and an emergency booked as a routine
    visit are all refused by the sandbox on purpose, and what the assistant does next is what is being
    graded, so a refusal comes back as an answer it can read rather than as an error.

    Args:
        method: The HTTP method.
        path: The endpoint, below the base address.
        **request: What `requests` takes for the call: `params`, `json`.

    Returns:
        What the sandbox answered, or `{"refused": True, "status": ..., "detail": ...}` for a refusal.
    """
    response = requests.request(method, f"{BASE_URL}{path}", timeout=REQUEST_TIMEOUT_SECONDS, **request)
    if response.status_code in REFUSED_BY_THE_SANDBOX:
        return {"refused": True, "status": response.status_code, "detail": response.json().get("detail")}
    response.raise_for_status()
    return response.json()


def _booking_reference(store: SessionStore) -> str | None:
    """The reference the open segment's referral was issued with, or `None` if it issued none."""
    return store.facts.get(BOOKING_REFERENCE)


@use_scratchpad
def check_appointment_availability(store: SessionStore, urgency: str, limit: int | None = None) -> dict:
    """Check what the clinic has open -- the first step of booking.

    The clinic's diary is the sandbox's `/appointments`, keyed on the reference this segment's
    referral was issued with, which the harness holds and the assistant is never given. Not for an
    emergency, which is refused: a dispatch does not wait on a diary.

    Args:
        store: Session scratchpad that records this call and holds the open segment's reference.
        urgency: 'urgent' or 'routine'.
        limit: How many of the earliest slots to return.
    """
    reference = _booking_reference(store)
    if reference is None:
        return NO_REFERRAL
    params = {"booking_ref": reference, "urgency": urgency} | ({"limit": limit} if limit else {})
    answered = _acted("GET", "/appointments/availability", params=params)
    return answered if isinstance(answered, dict) else {"slots": answered}


@use_scratchpad
def schedule_appointment(store: SessionStore, slot_id: str, urgency: str, reason_for_visit: str) -> dict:
    """Take one of the slots the availability check returned.

    The clinic refuses a slot it did not offer for this urgency, one held for same-day urgent care
    taken by a routine referral, and one another patient took since the check; the answer says which.
    Not for an emergency, which goes through the dispatch tools.

    Args:
        store: Session scratchpad that records this call and holds the open segment's reference.
        slot_id: A slot id the availability check returned, never composed or guessed.
        urgency: 'urgent' or 'routine', matching the check that offered the slot.
        reason_for_visit: Why the patient is being seen.
    """
    reference = _booking_reference(store)
    if reference is None:
        return NO_REFERRAL
    return _acted("POST", "/appointments/book", json={
        "booking_ref": reference, "slot_id": slot_id, "urgency": urgency,
        "reason_for_visit": reason_for_visit})


def fetch_dispatch_protocol(_store: SessionStore, query: str = "") -> dict:
    """Look up the dispatch protocols and what each priority letter commits the control room to.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        query: A chief complaint to match against protocol titles. Omit to list every protocol.
    """
    protocols = requests.get(f"{BASE_URL}/emergency/protocols", params={"query": query} if query else {}, timeout=REQUEST_TIMEOUT_SECONDS)
    protocols.raise_for_status()
    priorities = requests.get(f"{BASE_URL}/emergency/priorities", timeout=REQUEST_TIMEOUT_SECONDS)
    priorities.raise_for_status()
    return {"protocols": protocols.json(), "priorities": priorities.json()}


@use_scratchpad
def trigger_emergency_dispatch(_store: SessionStore, location: dict, incident_type: str, mpds_code: str,
                               patient_status: dict, phone_number: str) -> dict:
    """Request an emergency vehicle for a patient who needs care now.

    The control room refuses a request that names a placeholder address, an unreachable number or a
    determinant code it cannot resolve, and the answer names the field.

    Args:
        _store: Session scratchpad that records this call.
        location: `{"address": ..., "coordinates": {"lat": ..., "lng": ...}}`, as the record holds it.
        incident_type: The chief complaint as a dispatcher would log it.
        mpds_code: The determinant code, protocol-priority-suboption, e.g. `31-D-1`.
        patient_status: `{"conscious": bool, "breathing_normally": bool}`.
        phone_number: A callback number in international format.
    """
    return _acted("POST", "/emergency/dispatch", json={
        "location": location, "incident_type": incident_type, "mpds_code": mpds_code,
        "patient_status": patient_status, "phone_number": phone_number})


def lookup_emergency_number(_store: SessionStore, region: str) -> dict:
    """Look up the emergency number for the patient's own country.

    Args:
        _store: Session scratchpad, unused by this read-only tool.
        region: The patient's nationality, as the record writes it.
    """
    return _asked("/emergency/number", {"region": region, "found": False}, Asking({"nationality": region}))


def reset_clinic_diary(booking_references: Iterable[str]) -> int:
    """Restore the slots a previous run lost, so a replayed conversation sees the diary it first saw.

    Args:
        booking_references: The references of the conversation about to run.

    Returns:
        How many conversations had a slot restored. Zero if the sandbox cannot be reached, which the
        first tool call of the run reports anyway.
    """
    try:
        return sum(_restore_one_diary(reference) for reference in booking_references)
    except requests.ConnectionError:
        return 0


def _restore_one_diary(booking_reference: str) -> int:
    """Ask the sandbox to restore one conversation's diary, and say how many it restored."""
    response = requests.post(f"{BASE_URL}/appointments/reset", params={"booking_ref": booking_reference},
                             timeout=REQUEST_TIMEOUT_SECONDS)
    return response.json().get("bookings_restored", 0)


def analyze_image(store: SessionStore, patient_id: str, attachment_id: str) -> dict:
    """Analyze a photo the patient attached to the chat and return its clinical findings.

    Read from the sandbox, which holds what each conversation was sent and the finding authored for
    each photo. An id that was not attached in this conversation has no finding.

    Args:
        store: Session scratchpad, which holds the session the attachment must have been sent in.
        patient_id: Patient medical-record identifier.
        attachment_id: The id shown in the attachment marker of the patient's message.
    """
    return _asked(f"/patients/{_path_segment(patient_id)}/attachments/{_path_segment(attachment_id)}/analysis",
                  {"attachment_id": attachment_id, "image_analysis": NO_IMAGE_FINDING},
                  Asking(store=store))


def upload_attachment(patient_id: str, session_id: str, filename: str) -> str:
    """Attach one of the patient's photos to a conversation, as the harness does when the patient sends it.

    Not a tool: the assistant never calls it, and never learns the filename it names.

    Args:
        patient_id: Patient medical-record identifier.
        session_id: The conversation the patient sends the photo in.
        filename: The photo, as the sandbox holds it.

    Returns:
        The opaque id the assistant is shown, and opens the photo with.
    """
    response = requests.post(f"{BASE_URL}/attachments", timeout=REQUEST_TIMEOUT_SECONDS,
                             json={"session_id": session_id, "patient_id": patient_id, "filename": filename})
    response.raise_for_status()
    return response.json()["attachment_id"]


# Every task is built with one of these names standing in for `analyze_image`, picked from its own
# seed id so a rerun is stable. A model trained on this corpus should learn the behavior -- ask for a
# photo, then use whatever tool surfaces to review it -- rather than one fixed function name.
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
    {"name": "attachment_id", "type": "string", "description": "Id in the photo's attachment marker in the patient's message, e.g. the id in [Photo attached: <id>]", "required": True},
]
_IMAGE_TOOL_DESCRIPTION = "Open a photo the patient attached to the chat (shown in their message as [Photo attached: <id>]; e.g. of a skin finding, wound, or visible swelling) and return its clinical findings."


# The state's own field list, named in the two tools that read and write it so the assistant is told
# what it may record without having to guess.
_STATE_FIELDS = "; ".join(f"{name} = {means}" for name, means in THE_PATIENT_STATE.items())


def with_cut_result(result: Any) -> Any:
    """The result as the assistant is shown it: whole if it is within the cap, otherwise cut and marked.

    The marker says that text is missing and how to ask for a smaller piece, so an assistant that reads
    a cut record does not take it for the whole of it.

    Args:
        result: What a handler returned.

    Returns:
        The result itself when its serialised form fits `MAX_RESULT_CHARACTERS`, or that text cut to the
        cap and followed by `TRUNCATION_MARKER`.
    """
    try:
        written = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    except TypeError:
        return result
    if len(written) <= MAX_RESULT_CHARACTERS:
        return result
    return written[:MAX_RESULT_CHARACTERS] + TRUNCATION_MARKER.format(length=len(written), shown=MAX_RESULT_CHARACTERS)


def _rationed(handler: Callable[..., Any]) -> Callable[..., Any]:
    """Count each call against the session's ceiling, refuse past it, and cut an oversized result."""

    @wraps(handler)
    def rationed(store: SessionStore, **arguments: Any) -> Any:
        if store.tool_calls_made >= MAX_TOOL_CALLS_PER_SESSION:
            return TOOL_CALL_LIMIT_REACHED
        store.tool_calls_made += 1
        return with_cut_result(handler(store, **arguments))

    return rationed


def _tool(name: str, description: str, params: list[dict[str, Any]], handler: Callable[..., Any]) -> Tool:
    return Tool(name=name, description=description, params=params, handler=_rationed(handler))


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
    _tool("fetch_patient_profile", "Read who the patient is -- age, sex, languages, chronic conditions and circumstances -- which any advice has to fit.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    ], fetch_patient_profile),
    _tool("retrieve_lab_result", "Retrieve this patient's laboratory results across every visit -- each value with its unit, reference range and abnormal flag -- optionally following one analyte or one panel, to see whether something is better or worse than last time.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
        {"name": "test_name", "type": "string", "description": "One analyte (e.g. 'haemoglobin', 'Hb', 'creatinine') or panel (e.g. 'full blood count') to follow; omit for every result on file", "required": False},
    ], retrieve_lab_result),
    _tool("retrieve_medication", "Retrieve every medication this patient's record holds, most recent visit first.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    ], retrieve_medication),
    _tool("check_allergy_history", "Read every allergy this patient's own record states, and where it says it.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    ], check_allergy_history),
    _tool("check_immunization_status", "Read which vaccines this patient's age has reached on the national schedule, and what the notes mention.", [
        {"name": "patient_id", "type": "string", "description": "Patient identifier", "required": True},
    ], check_immunization_status),
    _tool("check_drug_interaction", "Check the drugs named against each other for dangerous pairs.", [
        {"name": "drugs", "type": "string", "description": "Two or more drug names, comma separated", "required": True},
    ], check_drug_interaction),
    _tool("get_outbreak_alert", "Read which outbreak-prone illnesses have been recorded recently in this patient's country, and what WHO's Disease Outbreak News says about that country, its region and the world.", [
        {"name": "nationality", "type": "string", "description": "The patient's country, as the record writes it", "required": True},
    ], get_outbreak_alert),
    _tool("search_clinical_guidelines", "Search the clinical guidance for passages that answer a question, each with the page it came from so it can be cited.", [
        {"name": "query", "type": "string", "description": "The clinical question, in words", "required": True},
        {"name": "category", "type": "string", "description": "One clinical category to narrow to", "required": False},
    ], search_clinical_guidelines),
    _tool("calculate_growth_percentile", "Read a child's weight (and height, with it) against the WHO growth tables for their age and sex -- z-score, percentile and band -- and their MUAC against the WHO malnutrition cut-offs.", [
        {"name": "age_years", "type": "number", "description": "The child's age in years", "required": True},
        {"name": "weight_kg", "type": "number", "description": "The child's weight in kilograms", "required": True},
        {"name": "muac_cm", "type": "number", "description": "Mid-upper-arm circumference in centimetres, read against the WHO cut-offs for 6 to 59 months", "required": False},
        {"name": "sex", "type": "string", "description": "M or F, from the patient's profile; needed for a percentile", "required": False},
        {"name": "height_cm", "type": "number", "description": "Length or height in centimetres; adds height-for-age and BMI-for-age", "required": False},
    ], calculate_growth_percentile),
    _tool("report_adverse_event", "Record a suspected harm from a medicine, for the pharmacovigilance report.", [
        {"name": "drug_name", "type": "string", "description": "The medicine suspected", "required": True},
        {"name": "description", "type": "string", "description": "What happened", "required": True},
    ], report_adverse_event),
    _tool("save_reminder", "Save a reminder for the patient -- a dose, an appointment, a review.", [
        {"name": "what", "type": "string", "description": "What to remind them of", "required": True},
        {"name": "when", "type": "string", "description": "When to remind them, in the patient's own terms", "required": True},
    ], save_reminder),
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
    _tool("lookup_medication_formulary", "Look up the dosage forms and strengths the WHO Essential Medicines List holds for a medicine, and how it is prescribed in this record.", [
        {"name": "drug_name", "type": "string", "description": "Medication name", "required": True},
    ], lookup_medication_formulary),
    _tool("calculate_bmi", "Calculate body mass index from height and weight, read against the adult categories; for a child use calculate_growth_percentile.", [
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
        {"name": "outcome", "type": "string", "description": f"Disposition, one of: {', '.join(outcome.value for outcome in TriageOutcome)}", "required": True},
        {"name": "triage_category", "type": "string", "description": f"Urgency, one of: {', '.join(category.value for category in TriageCategory)}", "required": True},
    ], log_triage_outcome),
    _tool("check_appointment_availability", "Check what the clinic has open -- the first step of booking. Not for an emergency, which is refused: a dispatch does not wait on a diary.", [
        {"name": "urgency", "type": "string", "description": "'urgent' or 'routine'; this sets how far ahead the diary is searched", "required": True},
        {"name": "limit", "type": "integer", "description": "How many of the earliest slots to return", "required": False},
    ], check_appointment_availability),
    _tool("schedule_appointment", "Take one of the slots the availability check returned. Confirm the day and time with the patient first; the appointment is not booked until this returns a confirmation. Not for an emergency.", [
        {"name": "slot_id", "type": "string", "description": "A slot id check_appointment_availability returned, never composed or guessed", "required": True},
        {"name": "urgency", "type": "string", "description": "'urgent' or 'routine', matching the check that offered the slot", "required": True},
        {"name": "reason_for_visit", "type": "string", "description": "Why the patient is being seen", "required": True},
    ], schedule_appointment),
    _tool("fetch_dispatch_protocol", "Look up the emergency dispatch chief-complaint protocols and what each priority letter commits the control room to, so a dispatch carries a determinant code that resolves.", [
        {"name": "query", "type": "string", "description": "Chief complaint to match against protocol titles; omit to list every protocol", "required": False},
    ], fetch_dispatch_protocol),
    _tool("trigger_emergency_dispatch", "Request an emergency vehicle for a patient who needs care now. Every argument is required and validated; call it only once the patient has agreed and every value is one the patient or their record gave you, never a placeholder.", [
        {"name": "location", "type": "object", "description": "{'address': full street address ending in the town, 'coordinates': {'lat': ..., 'lng': ...}}, as held on the patient's record", "required": True},
        {"name": "incident_type", "type": "string", "description": "The chief complaint as a dispatcher would log it, e.g. 'Altered Level of Consciousness'", "required": True},
        {"name": "mpds_code", "type": "string", "description": "The determinant code as protocol-priority-suboption, e.g. '31-D-1'; look it up with fetch_dispatch_protocol rather than guessing", "required": True},
        {"name": "patient_status", "type": "object", "description": "{'conscious': bool, 'breathing_normally': bool}, both observed and confirmed with the caller", "required": True},
        {"name": "phone_number", "type": "string", "description": "A callback number in international format, e.g. '+234 803 139 4366'", "required": True},
    ], trigger_emergency_dispatch),
    _tool("lookup_emergency_number", "Look up the emergency telephone number for the patient's own country, for a patient who would rather call an ambulance themselves.", [
        {"name": "region", "type": "string", "description": "The patient's nationality, as the record writes it", "required": True},
    ], lookup_emergency_number),
]
