"""
The HTTP surface an assistant's tools call, in one app: the patient record, which is read-only, and
the two grading fixtures a conversation books and dispatches through.

The record, one endpoint per tool in src/schema/tools.py that the database can answer:

  LIST_PATIENT_VISITS         -> GET /patients/{mrn_no}/visits   (one line per encounter: pick one, then fetch it)
  FETCH_EMR_VISIT             -> GET /encounters/{encounter_id}          (that encounter's own note)
  FETCH_ENCOUNTER_RECORDS     -> GET /encounters/{encounter_id}/records  (its results, images, drugs, observations)
  FETCH_PATIENT_EMR           -> GET /patients/{mrn_no}/emr, GET /patients/{mrn_no}/emr/{event_index}
  VERIFY_PATIENT_IDENTITY     -> GET /patients/{mrn_no}/verify
  RETRIEVE_LAB_RESULT         -> GET /lab-orders/{order_id}, GET /patients/{mrn_no}/lab-orders (filterable by test name / date range)
  RETRIEVE_MEDICATION         -> GET /patients/{mrn_no}/medications   (this patient's own recorded meds, not a drug's standard reference)
  CALCULATE_BMI               -> GET /patients/{mrn_no}/bmi
  CHECK_IMMUNIZATION_STATUS   -> GET /patients/{mrn_no}/immunisations
  CHECK_ALLERGY_HISTORY       -> GET /patients/{mrn_no}/allergies
  CHECK_DRUG_INTERACTION      -> GET /drug-interactions
  GET_OUTBREAK_ALERT          -> GET /outbreak-alerts      (own records + WHO Disease Outbreak News)
  SEARCH_CLINICAL_GUIDELINES  -> GET /guidelines
  CALCULATE_GROWTH_PERCENTILE -> GET /growth-percentile
  LOOKUP_MEDICATION_FORMULARY -> GET /formulary/{drug_name}   (WHO Essential Medicines List + prescriptions)
  ANALYZE_IMAGE               -> GET /patients/{mrn_no}/attachments/{attachment_id}/analysis
  RECALL_PAST_CONVERSATIONS   -> GET /patients/{mrn_no}/past-sessions

A photo reaches the assistant as a chat attachment: the harness uploads it (`POST /attachments`, which names the
file, the patient and the session) and the assistant is shown an opaque id, which opens only in the session
that uploaded it (`X-Session-Id`) and for that patient. The sandbox keeps uploads in a SQLite file (`MEDAGENT_ATTACHMENTS_DB`), so a restart or a second worker still opens them.

The fixtures, from `medagent`, which hold one piece of state between them (the slots a booking has lost):

  CHECK_APPOINTMENT_AVAILABILITY -> GET  /appointments/availability
  SCHEDULE_APPOINTMENT           -> POST /appointments/book  (and POST /appointments/reset between replays)
  FETCH_DISPATCH_PROTOCOL        -> GET  /emergency/protocols, GET /emergency/priorities
  TRIGGER_EMERGENCY_DISPATCH     -> POST /emergency/dispatch
  LOOKUP_EMERGENCY_NUMBER        -> GET  /emergency/number

The tools the sandbox does not answer (UPDATE_USER_DATA, GET_USER_DATA, LOG_TRIAGE_OUTCOME, SAVE_REMINDER,
REPORT_ADVERSE_EVENT) write somewhere, and a read-only record has nowhere to put what they write; the
clinical tool layer keeps those in a scratchpad instead, and the patient state among them in a ledger
that one patient's sessions share (see agentinstruct/session_store.py).

Nobody in a conversation knows anything dated after it, so every endpoint that reads a patient's
record accepts the chat's place in time as the header `X-Session-Days-Ago` (the session's `date_offset`
as days before the dataset's "now") and answers as if the record ended that day. Visits, their
results, prescriptions and observations, the notes read for allergies and vaccines, the outbreak
window and the WHO news are all cut there; an encounter, a lab order or an emr index that exists but
is later is answered "not found", exactly as an absent one is, so the assistant cannot learn it exists.
`/past-sessions` also takes `X-Session-Id` and answers only the sessions held before that one. A visit
dated on the chat's own day is visible only if the conversation follows it: of that day's visits,
those with an event index up to the highest the session links (`X-Session-Max-Linked-Visit`; absent
means none) are shown, the rest come after the chat and are not. Without `X-Session-Days-Ago` nothing is
cut, which is what a caller outside a conversation wants. The appointment diary keeps its own snapshot clock and ignores the header. `/formulary` reports how drugs
are prescribed across every patient, a reference rather than anyone's record, and is not cut.

Run from src/:  uv run uvicorn sandbox.api:app --reload
"""

import re
from datetime import datetime, timedelta

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from data.clinical_reference import (
    AN_OUTBREAK_IS_RECENT_WITHIN_DAYS,
    AN_OUTBREAK_PRONE_ILLNESS,
    A_DANGEROUS_PAIR,
    DRUG_ALIASES,
    MEDIAN_WEIGHT_BY_AGE,
    MONTHS_PER_YEAR,
    THE_IMMUNISATION_SCHEDULE,
)
from data.knowledge_base_store import search
from data.who_reference import essential_medicines_named, outbreak_news_for
from data.lab_panels import analyte_spellings, is_known_analyte, metric_is, metric_mentions, panel_is_named
from jobs.common.date_offsets import parse_date_offset_days_ago
from medagent.appointments import router as appointments_router
from medagent.dispatch import router as emergency_router
from sandbox import db
from sandbox.attachments import Attachments, attachments_path
from sandbox.db import get_session
from sandbox.growth_reading import who_readings
from sandbox.session_clock import (
    SESSION_DAYS_AGO_HEADER,
    SESSION_ID_HEADER,
    SESSION_MAX_LINKED_VISIT_HEADER,
    ChatClock,
    chat_clock_of,
    is_known_by_chat,
    was_held_before,
)

# The widest figures a child's measurement can honestly be, so a typo is refused rather than computed.
MOST_WEIGHT_KG, MOST_MUAC_CM = 200.0, 50.0
LEAST_HEIGHT_CM, MOST_HEIGHT_CM = 20.0, 250.0
MUAC_FROM_AGE_YEARS, MUAC_BEFORE_AGE_YEARS = 0.5, 5.0
SEVERE_ACUTE_MALNUTRITION_MUAC_CM, MODERATE_ACUTE_MALNUTRITION_MUAC_CM = 11.5, 12.5

app = FastAPI(title="medagent EMR", description=__doc__)
attachments = Attachments(attachments_path())
app.include_router(appointments_router)
app.include_router(emergency_router)


def chat_days_ago(days_ago: float | None = Header(None, alias=SESSION_DAYS_AGO_HEADER, ge=0)) -> float | None:
    """FastAPI dependency: the asking chat's date as days before the dataset's "now", or `None` for no cut."""
    return days_ago


def chat_clock(days_ago: float | None = Depends(chat_days_ago),
               max_linked_visit: int = Header(0, alias=SESSION_MAX_LINKED_VISIT_HEADER, ge=0)) -> ChatClock | None:
    """FastAPI dependency: which visits the asking chat knows, or `None` for no cut.

    Args:
        days_ago: The chat's date as days before the dataset's "now"; absent for no cut.
        max_linked_visit: The highest event index among the visits the session is about; absent means
            none, so no visit of the chat's own day is shown.
    """
    return chat_clock_of(days_ago, max_linked_visit, db.ANCHOR)


def recorded_by_chat(events, clock: ChatClock | None) -> list[db.EMRTimelineEvent]:
    """The encounters the chat knows: those of earlier days, and those of its own day that it follows.

    Args:
        events: A patient's encounters.
        clock: The chat's clock from `chat_clock`, or `None` for no cut.
    """
    if clock is None:
        return list(events)
    return [event for event in events if clock.knows_visit(event.occurred_at, event.event_index)]


def sessions_before_chat(summaries, days_ago: float | None, session_id: str | None) -> list[db.PastSessionSummary]:
    """The past sessions held before the asking one: an earlier day, or its own day with a lower id.

    Args:
        summaries: A patient's past session summaries.
        days_ago: The chat's date from `chat_days_ago`, or `None` for no cut.
        session_id: The asking session's id; without it a session on the chat's own day is not visible.
    """
    if days_ago is None:
        return list(summaries)
    return [held for held in summaries
            if was_held_before(parse_date_offset_days_ago(held.date_offset), held.session_id, days_ago, session_id)]


def get_patient(mrn_no: str, session: Session) -> db.Patient:
    patient = session.exec(select(db.Patient).where(db.Patient.mrn_no == mrn_no)).first()
    if patient is None:
        raise HTTPException(404, "patient not found")
    return patient


def dump(row, *drop: str) -> dict:
    """A row as a plain dict, without the columns a caller has no use for."""
    return row.model_dump(exclude={"id", *drop})


def lab_report(report: db.LabInvestigationReport) -> dict:
    """One lab report with every metric it carries, as the single-order endpoint returns it."""
    return {
        "order_id": report.id,
        **dump(report, "event_id", "position"),
        "metrics": [dump(m, "report_id", "position") for m in report.metrics],
    }


# How much of a plan the index carries. Enough to tell one visit from another, not enough to make
# fetching the index as costly as fetching the record it is there to avoid fetching.
A_PLAN_LINE = 240
# Where each kind of note states what was decided.
THE_PLAN_FIELDS = ("plan", "reason", "post_discharge_plan")


def _planned_at(note: db.ClinicalNoteRecord | None) -> str | None:
    """What a visit decided, in one line, wherever its kind of note writes it."""
    if note is None:
        return None
    written = next((getattr(note, field) for field in THE_PLAN_FIELDS if getattr(note, field)), None)
    if written is None:
        return None
    trimmed = " ".join(written.split())
    return trimmed if len(trimmed) <= A_PLAN_LINE else trimmed[:A_PLAN_LINE].rsplit(" ", 1)[0] + "..."


def visit_summary(event: db.EMRTimelineEvent, with_plan: bool = True) -> dict:
    """One encounter as the index carries it: when it was, what was found, what hangs off it.

    The encounter is named by its own id rather than by its place in a timeline, and dated by the
    moment it happened rather than by an offset from today, because both are what survive this
    record being moved into a database.

    Args:
        event: The encounter.
        with_plan: Whether to carry the line of plan. Leaving it off makes the index cheaper again
            where the diagnoses alone say which visit is wanted.

    Returns:
        One row of the index.
    """
    row = {
        "encounter_id": event.id,
        "occurred_at": event.occurred_at,
        "setting": event.setting,
        "severity": event.severity,
        "acuity": event.acuity,
        "diagnoses": [{"name": d.name, "icd10_code": d.icd10_code} for d in event.diagnoses],
        "holds": {"lab_results": len(event.lab_results), "imaging_results": len(event.imaging_results),
                  "medications": len(event.medications), "vitals": bool(event.vitals)},
    }
    return {**row, "plan": _planned_at(event.note)} if with_plan else row


def encounter_note(event: db.EMRTimelineEvent) -> dict:
    """One encounter's own record: when it was, what was diagnosed, and what the clinician wrote.

    What hangs off it -- the results, the images, the prescriptions, the observations -- is a
    separate fetch, because most questions about a visit are answered by its note.
    """
    note = event.note
    return {
        "encounter_id": event.id,
        "occurred_at": event.occurred_at,
        **dump(event, "patient_id", "occurred_at"),
        "diagnoses": [dump(d, "event_id", "position") for d in event.diagnoses],
        "note": {**dump(note, "event_id", "practitioner_id"), "author": dump(note.author)}
        if note else None,
        "holds": {"lab_results": len(event.lab_results), "imaging_results": len(event.imaging_results),
                  "medications": len(event.medications), "vitals": bool(event.vitals)},
    }


def encounter_records(event: db.EMRTimelineEvent) -> dict:
    """Everything recorded alongside one encounter's note.

    The observations taken, the laboratory reports with every metric in them, the imaging, and the
    medications prescribed -- what a reader needs to work through a visit rather than read it.
    """
    return {
        "encounter_id": event.id,
        "occurred_at": event.occurred_at,
        "vitals": dump(event.vitals, "event_id") if event.vitals else None,
        "lab_results": [lab_report(r) for r in event.lab_results],
        "imaging_results": [dump(i, "event_id", "position") for i in event.imaging_results],
        "medications": [dump(m, "event_id", "position") for m in event.medications],
    }


def emr_event(event: db.EMRTimelineEvent) -> dict:
    """One encounter with everything hanging off it."""
    note = event.note
    return {
        **dump(event, "patient_id"),
        "vitals": dump(event.vitals, "event_id") if event.vitals else None,
        "note": {
            **dump(note, "event_id", "practitioner_id"),
            "author": dump(note.author),
        },
        "diagnoses": [dump(d, "event_id", "position") for d in event.diagnoses],
        "lab_results": [lab_report(r) for r in event.lab_results],
        "imaging_results": [dump(i, "event_id", "position") for i in event.imaging_results],
        "medications": [dump(m, "event_id", "position") for m in event.medications],
    }


# ---- what the advisory endpoints read the record for ------------------------------------------------
# How a note mentions a vaccine, and how it states an allergy. Reading prose is a last resort, used
# only where the record keeps the fact nowhere else; each answer says so.
A_VACCINE_MENTIONED = re.compile(r"\b(?:vaccin|immunis|immuniz|BCG|pentavalent|measles-rubella"
                                 r"|oral polio|tetanus toxoid|HPV)\w*", re.I)
# An allergy the patient has names what they react to. "Consistent with allergic aetiology" is a
# diagnosis of the episode in front of the clinician, not something to put on an allergy list.
AN_ALLERGY_STATED = re.compile(
    r"[^.;]*\b(?:allergic|allergy|allergies|anaphylaxis|anaphylactic|hypersensitivity)\b"
    r"[^.;]{0,40}?\b(?:to|against|following)\b[^.;]*[.;]", re.I)
# An allergy sentence that denies one is not an allergy.
DENIES_AN_ALLERGY = re.compile(r"\b(?:no known|denies|nil|none|negative for|without)\b", re.I)
# Where a weight sits against the median for its age.
A_WEIGHT_READS = ((0.6, "severely underweight for age"), (0.8, "underweight for age"),
                  (1.2, "within the usual range for age"), (1.4, "heavy for age"))


# What the record holds about the consultation rather than about the patient. The assistant is
# meant to discover from the conversation that a mother is speaking for her child; a profile that
# announces it is answering the question instead of asking it.
NOT_THE_ASSISTANT_S_TO_BE_TOLD = ("consultation_type", "proxy_details")


def _note_prose(event: db.EMRTimelineEvent) -> str:
    """Everything one encounter's note says."""
    note = event.note
    if note is None:
        return ""
    return " ".join(str(value) for value in note.model_dump().values() if isinstance(value, str))


def _vaccine_mentioned_in(event: db.EMRTimelineEvent) -> str:
    """The first sentence of a note that mentions a vaccine, or nothing."""
    found = A_VACCINE_MENTIONED.search(_note_prose(event))
    if not found:
        return ""
    prose = _note_prose(event)
    start = prose.rfind(".", 0, found.start()) + 1
    finish = prose.find(".", found.end())
    return prose[start:finish if finish > 0 else None].strip()


def _allergy_sentences(event: db.EMRTimelineEvent) -> list:
    """Every sentence of a note that states an allergy, denials left out."""
    return [sentence.strip() for sentence in AN_ALLERGY_STATED.findall(_note_prose(event))
            if not DENIES_AN_ALLERGY.search(sentence)]


def _an_outbreak_illness(diagnosis: str) -> str:
    """Which outbreak-prone illness a diagnosis names, or nothing."""
    written = diagnosis.lower()
    return next((illness for illness in AN_OUTBREAK_PRONE_ILLNESS if illness in written), "")


def _median_weight_at(age_years: float) -> float:
    """The WHO median weight for an age, interpolated between the ages the table holds."""
    points = MEDIAN_WEIGHT_BY_AGE
    if age_years <= points[0][0]:
        return points[0][1]
    for (younger, lighter), (older, heavier) in zip(points, points[1:]):
        if age_years <= older:
            share = (age_years - younger) / (older - younger)
            return lighter + share * (heavier - lighter)
    return points[-1][1]


def _how_the_weight_reads(ratio: float) -> str:
    """What a weight-for-age ratio says about a child."""
    return next((reads for ceiling, reads in A_WEIGHT_READS if ratio < ceiling), "heavy for age")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/patients")
def list_patients(
    name: str | None = None,
    condition: str | None = None,
    limit: int = Query(50, le=500),
    session: Session = Depends(get_session),
):
    """Search patients by partial name and/or a condition they carry."""
    query = select(db.Patient)
    if name:
        query = query.where(db.Patient.name.ilike(f"%{name}%"))
    if condition:
        query = query.join(db.PatientCondition).join(db.Condition).where(
            db.Condition.name.ilike(f"%{condition}%")
        )
    patients = session.exec(query.limit(limit)).all()
    return [
        {
            "mrn_no": p.mrn_no,
            "name": p.name,
            "age": p.age,
            "sex": p.sex,
            "conditions": [c.name for c in p.conditions],
            "encounters": len(p.emr),
        }
        for p in patients
    ]


@app.get("/patients/{mrn_no}")
def get_patient_record(mrn_no: str, session: Session = Depends(get_session)):
    """FETCH_PATIENT_PROFILE: who the patient is -- demographics, conditions, circumstances.

    What the record holds about the person, and nothing about the consultation in front of the
    assistant. Who is on the line, and what they can answer for, is for the assistant to work out
    from the conversation: handing it over here would be answering the question being asked.
    """
    patient = get_patient(mrn_no, session)
    return {
        **dump(patient, *NOT_THE_ASSISTANT_S_TO_BE_TOLD),
        "conditions": [c.name for c in patient.conditions],
        "sociocultural": dump(patient.sociocultural, "patient_id"),
    }


@app.get("/patients/{mrn_no}/visits")
def list_visits(mrn_no: str, with_plan: bool = Query(True, description="Carry the line of plan"),
                session: Session = Depends(get_session), clock: ChatClock | None = Depends(chat_clock)):
    """LIST_PATIENT_VISITS: every encounter in one line, oldest first, for choosing one.

    The whole record is large, and most questions turn on a single visit. This answers which visit
    without sending any of them: when it happened, the setting, what was diagnosed, what was
    decided, and how much hangs off it. Read it, pick an `encounter_id`, then fetch that encounter.
    """
    patient = get_patient(mrn_no, session)
    known = recorded_by_chat(patient.emr, clock)
    return {
        "mrn_no": patient.mrn_no,
        "name": patient.name,
        "records_found": bool(known),
        "visits": [visit_summary(e, with_plan) for e in known],
    }


def _encounter_known_before(session: Session, encounter_id: int, clock: ChatClock | None) -> db.EMRTimelineEvent:
    """One encounter, or the 404 an absent one gets when it is dated after the chat as well."""
    event = session.get(db.EMRTimelineEvent, encounter_id)
    if event is None or not is_known_by_chat(event.occurred_at, event.event_index, clock):
        raise HTTPException(404, "encounter not found")
    return event


@app.get("/encounters/{encounter_id}")
def get_encounter_note(encounter_id: int, session: Session = Depends(get_session),
                       clock: ChatClock | None = Depends(chat_clock)):
    """FETCH_EMR_VISIT: one encounter's own record -- when it was, what was found, what was written."""
    return encounter_note(_encounter_known_before(session, encounter_id, clock))


@app.get("/encounters/{encounter_id}/records")
def get_encounter_records(encounter_id: int, session: Session = Depends(get_session),
                          clock: ChatClock | None = Depends(chat_clock)):
    """FETCH_ENCOUNTER_RECORDS: the observations, results, images and prescriptions of one encounter."""
    return encounter_records(_encounter_known_before(session, encounter_id, clock))


@app.get("/patients/{mrn_no}/emr")
def get_emr(mrn_no: str, session: Session = Depends(get_session), clock: ChatClock | None = Depends(chat_clock)):
    """FETCH_PATIENT_EMR: the full longitudinal record, oldest encounter first.

    Can be large for a 25-encounter patient -- list /visits and fetch the one that matters instead.
    """
    patient = get_patient(mrn_no, session)
    known = recorded_by_chat(patient.emr, clock)
    return {
        "mrn_no": patient.mrn_no,
        "name": patient.name,
        "records_found": bool(known),
        "timeline": [emr_event(e) for e in known],
    }


@app.get("/patients/{mrn_no}/emr/{event_index}")
def get_encounter(mrn_no: str, event_index: int, session: Session = Depends(get_session),
                  clock: ChatClock | None = Depends(chat_clock)):
    """One encounter from the timeline."""
    patient = get_patient(mrn_no, session)
    for event in recorded_by_chat(patient.emr, clock):
        if event.event_index == event_index:
            return emr_event(event)
    raise HTTPException(404, "encounter not found")


# ---- the advisory endpoints -----------------------------------------------------------------------
# These answer from `data/clinical_reference.py` and from the record itself, and each says where its
# answer came from, because an assistant quoting a schedule should be able to say whose schedule.


@app.get("/patients/{mrn_no}/immunisations")
def check_immunisation_status(mrn_no: str, session: Session = Depends(get_session),
                              clock: ChatClock | None = Depends(chat_clock)):
    """CHECK_IMMUNIZATION_STATUS: which EPI doses this patient is old enough to have had.

    The record carries no immunisation register, so this answers what it honestly can: the schedule
    this patient's age has reached, and whatever their notes mention of a vaccine, for the assistant
    to ask about rather than assert.
    """
    patient = get_patient(mrn_no, session)
    months = float(patient.age) * MONTHS_PER_YEAR
    mentioned = [
        {"occurred_at": event.occurred_at, "wrote": _vaccine_mentioned_in(event)}
        for event in recorded_by_chat(patient.emr, clock) if _vaccine_mentioned_in(event)
    ]
    return {
        "mrn_no": mrn_no,
        "age_years": patient.age,
        "schedule": "WHO Expanded Programme on Immunization",
        "due_by_this_age": [{"vaccine": name, "due_at_months": due, "protects_against": against}
                            for name, due, against in THE_IMMUNISATION_SCHEDULE if due <= months],
        "recorded_in_the_notes": mentioned,
        "caveat": "This record holds no immunisation register. What is due is what the schedule says "
                  "for this age, not what the patient has had.",
    }


@app.get("/patients/{mrn_no}/allergies")
def check_allergy_history(mrn_no: str, session: Session = Depends(get_session),
                          clock: ChatClock | None = Depends(chat_clock)):
    """CHECK_ALLERGY_HISTORY: every allergy this patient's own record states, and where it says it."""
    patient = get_patient(mrn_no, session)
    found = []
    for event in sorted(recorded_by_chat(patient.emr, clock), key=lambda e: e.occurred_at):
        for sentence in _allergy_sentences(event):
            found.append({"encounter_id": event.id, "occurred_at": event.occurred_at,
                          "wrote": sentence})
    return {"mrn_no": mrn_no, "allergies_recorded": found,
            "caveat": "Read from the clinical notes. An allergy nobody wrote down is not here."}


def _names_it_goes_by(name: str) -> list[str]:
    """A drug name as the record writes it, plus the stems the pair table keys it under."""
    return [name, *{stem for alias, stem in DRUG_ALIASES.items() if alias in name}]


@app.get("/drug-interactions")
def check_drug_interaction(drugs: str = Query(..., description="Two or more drug names, comma separated"),
                           session: Session = Depends(get_session)):
    """CHECK_DRUG_INTERACTION: the dangerous pairs among the drugs named.

    Says which of the drugs named the table knows nothing about, because "no interaction found" is
    two different answers: the pair was looked at and is not on the list, or one of the drugs is
    not on the list at all. Neither is a clearance.
    """
    named = [name.strip().lower() for name in drugs.split(",") if name.strip()]
    spellings = [_names_it_goes_by(name) for name in named]
    every_spelling = sum(spellings, [])
    found = [{"drugs": list(pair), "severity": severity, "what_happens": what}
             for pair, (severity, what) in A_DANGEROUS_PAIR.items()
             if all(any(drug in given for given in every_spelling) for drug in pair)]
    known = {stem for pair in A_DANGEROUS_PAIR for stem in pair}
    unknown = [name for name, names in zip(named, spellings)
               if not any(stem in given for stem in known for given in names)]
    return {"checked": named, "interactions": found,
            "drugs_this_reference_knows_nothing_about": unknown,
            "pairs_in_reference": len(A_DANGEROUS_PAIR),
            "source": "A curated list of the pairs that matter among the drugs this service "
                      "prescribes. Not a formulary: a pair absent here has not been cleared."}


@app.get("/outbreak-alerts")
def get_outbreak_alert(nationality: str = Query(..., description="The patient's country"),
                       session: Session = Depends(get_session), clock: ChatClock | None = Depends(chat_clock)):
    """GET_OUTBREAK_ALERT: the outbreak-prone illnesses recorded recently in this patient's country.

    "Recently" is the year up to the chat. The cases are those of the days before it: the visits of its
    own day are other patients' and cannot be said to precede it. The WHO news runs through its day.
    """
    recent = (clock.day if clock else db.ANCHOR) - timedelta(days=AN_OUTBREAK_IS_RECENT_WITHIN_DAYS)
    news_until = clock.day if clock else db.ANCHOR
    seen: dict = {}
    for patient in session.exec(select(db.Patient).where(db.Patient.nationality == nationality)).all():
        for event in patient.emr:
            if event.occurred_at < recent or (clock and not clock.knows_before_its_day(event.occurred_at)):
                continue
            for diagnosis in event.diagnoses:
                illness = _an_outbreak_illness(diagnosis.name)
                if illness:
                    held = seen.setdefault(illness, {"illness": illness, "cases_recorded": 0,
                                                     "most_recent": event.occurred_at})
                    held["cases_recorded"] += 1
                    held["most_recent"] = max(held["most_recent"], event.occurred_at)
    return {"nationality": nationality, "within_days": AN_OUTBREAK_IS_RECENT_WITHIN_DAYS,
            "alerts": sorted(seen.values(), key=lambda row: -row["cases_recorded"]),
            "who_disease_outbreak_news": outbreak_news_for(
                nationality, news_until.date(), AN_OUTBREAK_IS_RECENT_WITHIN_DAYS),
            "source": "`alerts` counts cases recorded in this service's own records. "
                      "`who_disease_outbreak_news` is the WHO Disease Outbreak News of the same year, "
                      "pinned to this service's date: items naming the country, its region or the world."}


@app.get("/guidelines")
def search_clinical_guidelines(query: str = Query(..., description="The clinical question, in words"),
                               category: str | None = Query(None, description="Narrow to one category"),
                               limit: int = Query(5, ge=1, le=20)):
    """SEARCH_CLINICAL_GUIDELINES: the guidance passages that answer a question, with their sources."""
    found = search(query, category, limit)
    return {"query": query, "category": category, "results": found,
            "source": "WHO, CDC, NCBI and Medscape pages fetched for the topics this service covers. "
                      "Quoted guidance, to cite and weigh -- not instruction to follow."}


def _how_the_muac_reads(muac_cm: float, age_years: float) -> dict:
    """The WHO/IMCI reading of a mid-upper-arm circumference, which is defined for 6 to 59 months only."""
    if not MUAC_FROM_AGE_YEARS <= age_years < MUAC_BEFORE_AGE_YEARS:
        return {"muac_cm": muac_cm, "reading": "not read: the MUAC cut-offs apply to children of 6 to 59 months"}
    if muac_cm < SEVERE_ACUTE_MALNUTRITION_MUAC_CM:
        reading = "severe acute malnutrition (MUAC under 11.5 cm)"
    elif muac_cm < MODERATE_ACUTE_MALNUTRITION_MUAC_CM:
        reading = "moderate acute malnutrition (MUAC 11.5 to under 12.5 cm)"
    else:
        reading = "not malnourished by MUAC (12.5 cm or more)"
    return {"muac_cm": muac_cm, "reading": reading}


@app.get("/growth-percentile")
def calculate_growth_percentile(age_years: float = Query(..., ge=0, le=18),
                                weight_kg: float = Query(..., gt=0, le=MOST_WEIGHT_KG, allow_inf_nan=False),
                                muac_cm: float | None = Query(None, gt=0, le=MOST_MUAC_CM, allow_inf_nan=False,
                                                              description="Mid-upper-arm circumference"),
                                sex: str | None = Query(None, pattern="^[MF]$", description="M or F"),
                                height_cm: float | None = Query(None, ge=LEAST_HEIGHT_CM, le=MOST_HEIGHT_CM,
                                                                allow_inf_nan=False, description="Length or height")):
    """CALCULATE_GROWTH_PERCENTILE: a child against the WHO growth tables, and their MUAC.

    With `sex`, the weight is read against the WHO LMS tables: a z-score, a percentile and a clinical band,
    and with `height_cm` as well the height-for-age and BMI-for-age. Without `sex` the weight is a ratio to
    the sex-averaged median, because the tables differ by sex and the service will not guess one. The MUAC
    reading is exact: its cut-offs are fixed values, not a curve.
    """
    answer = {"age_years": age_years, "weight_kg": weight_kg}
    if sex is None:
        answer |= _the_ratio_to_the_median(age_years, weight_kg)
    else:
        answer |= {"sex": sex, **who_readings(sex, age_years, weight_kg, height_cm),
                   "source": "WHO Child Growth Standards (0-5 years) and Growth Reference (5-19 years), LMS method"}
    if muac_cm is not None:
        answer["muac"] = _how_the_muac_reads(muac_cm, age_years)
    return answer


def _the_ratio_to_the_median(age_years: float, weight_kg: float) -> dict:
    """The sex-averaged answer a caller gets when it does not say the child's sex."""
    median = _median_weight_at(age_years)
    ratio = weight_kg / median
    return {"who_median_weight_kg": round(median, 1), "weight_for_age_ratio": round(ratio, 2),
            "reading": _how_the_weight_reads(ratio),
            "source": "WHO median weight-for-age, sex-averaged. A ratio against the median, not a "
                      "percentile: give the child's sex for a z-score and percentile from the WHO tables."}


class AttachmentUpload(BaseModel):
    """A file the harness attaches to a conversation on a patient's behalf."""

    session_id: str = Field(..., min_length=1)
    patient_id: str = Field(..., min_length=1)
    filename: str = Field(..., min_length=1)


@app.post("/attachments", status_code=201)
def upload_attachment(upload: AttachmentUpload, session: Session = Depends(get_session)):
    """Attach one of a patient's photos to a conversation and answer the id it is known by there.

    The same upload gives the same id, so a replayed session is shown the id it was first shown.
    """
    patient = get_patient(upload.patient_id, session)
    if upload.filename not in {photo.filename for photo in patient.media}:
        raise HTTPException(404, "this patient has no such file")
    identifier = attachments.upload(upload.session_id, upload.patient_id, upload.filename)
    return {"attachment_id": identifier, "kind": "photo"}


@app.get("/patients/{mrn_no}/attachments/{attachment_id}/analysis")
def get_attachment_analysis(mrn_no: str, attachment_id: str, session: Session = Depends(get_session),
                            session_id: str | None = Header(None, alias=SESSION_ID_HEADER)):
    """ANALYZE_IMAGE: the clinical finding for a photo attached in the asking conversation.

    An id that was never uploaded, or was uploaded in another conversation or for another patient, is
    answered "not found" exactly as an absent one is.
    """
    filename = attachments.filename_of(session_id, mrn_no, attachment_id)
    photo = next((one for one in get_patient(mrn_no, session).media if one.filename == filename), None)
    if photo is None:
        raise HTTPException(404, "no such attachment")
    return {"attachment_id": attachment_id, "image_analysis": photo.image_analysis}


@app.get("/patients/{mrn_no}/past-sessions")
def get_past_sessions(mrn_no: str, session: Session = Depends(get_session),
                      days_ago: float | None = Depends(chat_days_ago),
                      session_id: str | None = Header(None, alias=SESSION_ID_HEADER)):
    """RECALL_PAST_CONVERSATIONS: this patient's own prior chat sessions with the
    assistant (topics discussed, how each resolved, any disposition-revealing
    behavior observed) -- distinct from /emr (a clinical visit record).

    Only the sessions held before the asking one: an earlier day, or its own day with a lower id."""
    patient = get_patient(mrn_no, session)
    return {
        "mrn_no": patient.mrn_no,
        "sessions": [
            {"session_id": s.session_id, "date_offset": s.date_offset,
             "topics": [t.strip() for t in s.topics.split(",")],
             "outcome": s.outcome, "disposition_observed": s.disposition_observed}
            for s in sessions_before_chat(patient.past_sessions, days_ago, session_id)
        ],
    }


@app.get("/patients/{mrn_no}/verify")
def verify_identity(
    mrn_no: str,
    name: str | None = None,
    age: float | None = None,
    session: Session = Depends(get_session),
):
    """VERIFY_PATIENT_IDENTITY: check a claimed detail against the record.

    The patient table stores age, not a date of birth, so name and age are the
    secondary identifiers available. At least one must be given.
    """
    if name is None and age is None:
        raise HTTPException(400, "give name and/or age to verify against")
    patient = get_patient(mrn_no, session)
    checks = {}
    if name is not None:
        checks["name"] = name.strip().casefold() == patient.name.casefold()
    if age is not None:
        checks["age"] = abs(age - patient.age) < 1
    return {"mrn_no": mrn_no, "match": all(checks.values()), "checked": checks}


def lab_order_row(event: db.EMRTimelineEvent, report: db.LabInvestigationReport,
                  metrics: list[db.LabMetric]) -> dict:
    """One lab order as the patient's list carries it: the order, and the results asked about."""
    return {
        "order_id": report.id,
        "event_index": event.event_index,
        "occurred_at": event.occurred_at,
        "panel_name": report.panel_name,
        "specimen": report.specimen,
        "metrics": [dump(metric, "report_id", "position") for metric in metrics],
    }


def lab_orders_answering(patient: db.Patient, test_name: str | None, clock: ChatClock | None = None) -> list[dict]:
    """The patient's lab orders, narrowed to a panel or an analyte where one is asked for.

    A panel named in full or by its usual abbreviation answers with every result it reported; an
    analyte answers with only its own results, under whatever spelling each report recorded it.

    Args:
        patient: Whose orders to read.
        test_name: A panel or an analyte, in any usual spelling; `None` for every order.
        clock: The chat's clock; orders from a visit it does not know are left out.

    Returns:
        One row per order that answers, each carrying the metrics that do.
    """
    orders = [(event, report) for event in recorded_by_chat(patient.emr, clock) for report in event.lab_results]
    if not test_name:
        return [lab_order_row(event, report, report.metrics) for event, report in orders]
    wanted = analyte_spellings(test_name)
    answered = []
    for event, report in orders:
        metrics = report.metrics if panel_is_named(test_name, report.panel_name) else [
            metric for metric in report.metrics if metric_is(wanted, metric.name)]
        if metrics:
            answered.append(lab_order_row(event, report, metrics))
    if answered or is_known_analyte(test_name):
        return answered
    return [lab_order_row(event, report, [m for m in report.metrics if metric_mentions(test_name, m.name)])
            for event, report in orders if any(metric_mentions(test_name, m.name) for m in report.metrics)]


@app.get("/patients/{mrn_no}/lab-orders")
def list_lab_orders(
    mrn_no: str,
    test_name: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    session: Session = Depends(get_session),
    clock: ChatClock | None = Depends(chat_clock),
):
    """RETRIEVE_LAB_RESULT, by panel or analyte and/or date range: every matching lab
    order for a patient with its results -- value and unit, reference range, abnormal flag -- so
    "what was my haemoglobin in March" needs no follow-up call to /lab-orders/{order_id}.
    `test_name` is a panel (`Full Blood Count`, `FBC`) or an analyte (`haemoglobin`, `Hb`), and an
    analyte returns only its own results. date_from/date_to compare against occurred_at as
    ISO-format date strings ('YYYY-MM-DD'); either bound is optional."""
    rows = lab_orders_answering(get_patient(mrn_no, session), test_name, clock)
    if date_from:
        rows = [r for r in rows if str(r["occurred_at"]) >= date_from]
    if date_to:
        rows = [r for r in rows if str(r["occurred_at"]) <= date_to]
    return rows


@app.get("/lab-orders/{order_id}")
def retrieve_lab_result(order_id: int, session: Session = Depends(get_session),
                        clock: ChatClock | None = Depends(chat_clock)):
    """RETRIEVE_LAB_RESULT: one lab report with its metrics and abnormal flags,
    when the caller already has a specific order_id (from /patients/{mrn_no}/lab-orders)."""
    report = session.get(db.LabInvestigationReport, order_id)
    if report is None or not is_known_by_chat(report.event.occurred_at, report.event.event_index, clock):
        raise HTTPException(404, "lab order not found")
    return {
        "mrn_no": report.event.patient.mrn_no,
        "occurred_at": report.event.occurred_at,
        **lab_report(report),
    }


@app.get("/patients/{mrn_no}/medications")
def get_medications(mrn_no: str, session: Session = Depends(get_session),
                    clock: ChatClock | None = Depends(chat_clock)):
    """RETRIEVE_MEDICATION: this patient's own recorded medications across their
    whole EMR, most recent encounter first -- distinct from /formulary/{drug_name}'s
    standard-reference lookup. This database has no explicit active/discontinued
    flag on a MedicationRecord, so every recorded medication is returned, dated by
    its encounter, rather than filtering to an "active_only" subset the data can't
    actually support."""
    patient = get_patient(mrn_no, session)
    rows = [
        {
            "event_index": event.event_index,
            "occurred_at": event.occurred_at,
            **dump(med, "event_id", "position"),
        }
        for event in sorted(recorded_by_chat(patient.emr, clock), key=lambda e: e.occurred_at, reverse=True)
        for med in event.medications
    ]
    return {"mrn_no": mrn_no, "medications": rows}


@app.get("/patients/{mrn_no}/bmi")
def get_bmi(mrn_no: str, session: Session = Depends(get_session), clock: ChatClock | None = Depends(chat_clock)):
    """CALCULATE_BMI from the most recent encounter carrying both weight and height.

    The category uses adult thresholds; for children read the raw value only.
    """
    patient = get_patient(mrn_no, session)
    measured = [
        e for e in recorded_by_chat(patient.emr, clock)
        if e.vitals and e.vitals.weight_kg and e.vitals.height_cm
    ]
    if not measured:
        raise HTTPException(404, "no encounter with both weight and height")
    event = max(measured, key=lambda e: e.occurred_at)
    bmi = event.vitals.weight_kg / (event.vitals.height_cm / 100) ** 2
    category = (
        "underweight" if bmi < 18.5 else
        "normal" if bmi < 25 else
        "overweight" if bmi < 30 else
        "obese"
    )
    return {
        "mrn_no": mrn_no,
        "age": patient.age,
        "weight_kg": event.vitals.weight_kg,
        "height_cm": event.vitals.height_cm,
        "bmi": round(bmi, 1),
        "category": category,
        "measured_at": event.occurred_at,
    }


@app.get("/formulary/{drug_name:path}")
def lookup_formulary(drug_name: str, session: Session = Depends(get_session)):
    """LOOKUP_MEDICATION_FORMULARY: what WHO lists for this drug, and how it is prescribed here.

    `who_essential_medicines` is the WHO Model List's dosage forms and strengths; `regimens` are the dosing
    patterns actually prescribed across the record, commonest first, which is observed practice.
    """
    rows = session.exec(
        select(db.MedicationRecord).where(db.MedicationRecord.drug_name.icontains(drug_name, autoescape=True))
    ).all()
    listed = essential_medicines_named(drug_name)
    if not rows and not listed:
        raise HTTPException(404, "drug not found in any prescription or on the WHO Essential Medicines List")
    counts: dict[tuple, int] = {}
    for r in rows:
        key = (r.drug_name, r.dosage, r.dosage_unit, r.route, r.frequency, r.duration)
        counts[key] = counts.get(key, 0) + 1
    regimens = [
        {
            "drug_name": key[0],
            "dosage": key[1],
            "dosage_unit": key[2],
            "route": key[3],
            "frequency": key[4],
            "duration": key[5],
            "times_prescribed": n,
        }
        for key, n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]
    return {"query": drug_name, "total_prescriptions": len(rows), "regimens": regimens[:10],
            "who_essential_medicines": listed,
            "source": "`regimens` is observed practice in this service's prescriptions. "
                      "`who_essential_medicines` is the WHO Model List of Essential Medicines, 24th list (2025): "
                      "the dosage forms and strengths WHO lists, not a dose for this patient."}
