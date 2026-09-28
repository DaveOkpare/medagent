"""Build one refinement request per EMR encounter that is thinner than the visit it describes.

Stage 2 (`jobs.event_timeline`) wrote one note, one set of observations and one set of results per
encounter, because that is all `EMRTimelineEvent` had room for. This stage asks for the rest: the
observation chart kept through an admission, the investigations repeated to see which way the
patient was going, the day-by-day course, and a note in the voice of the cadre who signed it.

Two rules hold the corpus together while this happens:

* `event_index` never changes. The chat sessions point at encounters by index, so enrichment
  happens in place and every existing link stays valid.
* The clinical facts already recorded are fixed. Diagnoses, the drugs, the arrival observations and
  every result already present are given to the model as given, not as suggestions.
"""

import json
import re
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from data.emr_refinement_seeds import (
    RECOVERY_TIMES,
    cadre_habit,
    monitoring_for,
    observation_times,
    stay_nights,
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COHORTS: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}
# The settings where a stay has a chart behind it. An outpatient visit is one moment and is refined
# for depth and voice only.
ADMITTED_SETTINGS = ("Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room")
OPERATIVE_NOTE = "Surgical / Operative Procedure Note"

# How the same visit can be written up differently by two clinicians of the same cadre.
NOTE_SHAPES = (
    "headed sections, each finding under its heading",
    "flowing clinical prose, no lists",
    "numbered problems carried through to numbered plans",
    "a chronological account, timed",
)
SEGMENT_CHARS = 260
MAX_PRIOR = 6


def _load(cohort: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """The patients, EMR and session seeds of one cohort."""
    patients_file, emr_file, seeds_file = COHORTS[cohort]
    patients = {entry["mrn_no"]: entry for entry in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    return (patients, json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8")),
            json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8")))


def is_admission(event: Dict[str, Any]) -> bool:
    """Whether this encounter is a stay in a bed rather than a single visit."""
    return (event["metadata"].get("setting") in ADMITTED_SETTINGS
            or str((event.get("note") or {}).get("note_type", "")).startswith(("ICU", "Inpatient", "Surgical")))


def already_refined(event: Dict[str, Any]) -> bool:
    """Whether this encounter already carries what this stage adds."""
    if event.get("is_refined"):
        return True
    if is_admission(event):
        return bool(event.get("observation_chart"))
    return any(panel.get("day") or panel.get("indication") for panel in event.get("lab_results") or [])


def _linked_segments(seed: Dict[str, Any], event_index: int) -> Tuple[str, ...]:
    """What the patient discussed in chat about this particular encounter."""
    briefs = []
    for session in seed.get("sessions") or []:
        for segment in session.get("segments") or []:
            if event_index not in (segment.get("linked_emr_event_indices") or []):
                continue
            briefs.append(f"[{segment.get('discussion_type')}] {segment.get('specific_condition_name')}: "
                          f"{re.sub(r'\\s+', ' ', str(segment.get('details') or ''))[:SEGMENT_CHARS]}")
    return tuple(briefs)


def _prior_course(events: List[Dict[str, Any]], event_index: int) -> Tuple[str, ...]:
    """The patient's earlier encounters in one line each, so this note continues a history."""
    earlier = [e for e in events if e["metadata"]["event_index"] < event_index]
    lines = [f"{e['metadata']['date_offset']}: {e['metadata'].get('linked_condition')} "
             f"({e['metadata'].get('severity')}, {e['metadata'].get('setting')}) -> "
             f"{', '.join(d['name'] for d in e['metadata'].get('diagnoses') or [])}"
             for e in earlier[-MAX_PRIOR:]]
    return tuple(lines)


def _note_shape(mrn: str, event_index: int) -> str:
    """One of several ways to lay a note out, stable for a given encounter."""
    return NOTE_SHAPES[zlib.crc32(f"{mrn}:{event_index}".encode()) % len(NOTE_SHAPES)]


def targets(cohort: str) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]]:
    """Every encounter of one cohort that this stage has work to do on.

    Args:
        cohort: `train` or `eval`.

    Yields:
        (patient, event, the patient's events, the patient's session seed).
    """
    patients, emr, seeds = _load(cohort)
    for mrn, events in emr.items():
        patient = patients.get(mrn)
        if patient is None:
            continue
        for event in events:
            if not already_refined(event):
                yield patient, event, events, seeds.get(mrn) or {}


SYSTEM_PROMPT = (
    "You are a clinician completing a patient's hospital record. The facts of the encounter are "
    "already established and are not yours to change; what is missing is the depth a real chart "
    "carries -- the observations taken through the stay, the bloods repeated to see which way the "
    "patient was going, the day-by-day course, and a note written in the voice of the cadre who "
    "signed it. Reply with one JSON object and nothing else: no prose around it, no code fence."
)

FIXED_RULES = (
    "Rules that cannot be broken:",
    "1. Return exactly the keys listed under RETURN. Every note field keeps its existing name.",
    "2. Do not change any diagnosis, any medication order, or the arrival observations. Every "
    "laboratory and imaging result already recorded must still be present, with the same values.",
    "3. Every number you add must be clinically possible for this patient's age and weight, and must "
    "move the way the condition and the treatment given would move it.",
    "4. Never write that a friend, colleague, neighbour or co-worker attended.",
    "5. Name no past condition that is not in this patient's problem list, and state a gestational "
    "age only where one is given.",
    "6. Keep British clinical spelling: haemorrhage, oedema, anaemia, paracetamol.",
    "7. Write the note as a clinician writes for the next reader, not as a summary of these "
    "instructions. Do not mention charts, protocols or styles by name.",
)

DISCHARGE_NOTE = "Hospital Discharge Summary"

# A discharge summary is read by whoever sees the patient next, so it has to answer: how sick were
# they on arrival, how long did they stay, and how were they the day they went home.
DISCHARGE_BRIEF = (
    "- this is the summary the next clinician reads, so it states the observations on admission and "
    "the observations on the day of discharge, both as numbers",
    "- it says how many days the patient stayed, and what happened on which day",
    "- the discharge condition is what the patient could actually do that day: eating, walking, "
    "wound state, what they went home on",
)

ADMISSION_RETURN = (
    '"note": {the same keys as the existing note, each a string}',
    '"length_of_stay_days": integer nights in the bed',
    '"observation_chart": [{"day": int, "clock_time": "HH:MM", "vitals": {"BP","PR","Temp_celsius",'
    '"RR","oxygen_saturation_pct"}, "pain_score": 0-10 or null, "consciousness": str or null, '
    '"early_warning_score": int or null, "nursing_note": str or null}]',
    '"fluid_balance": [{"day": int, "oral_intake_ml": int, "intravenous_intake_ml": int, '
    '"urine_output_ml": int, "other_losses_ml": int or null, "balance_ml": int, "notes": str or null}]',
    '"lab_results": [every existing panel, each with "day" and where it was repeated an "indication", '
    'plus the repeat draws the monitoring below calls for -- same shape as the existing entries]',
    '"imaging_results": [every existing study, each with "day" and "indication"]',
)
VISIT_RETURN = (
    '"note": {the same keys as the existing note, each a string}',
    '"lab_results": [every existing panel, unchanged, each with an "indication" saying why it was sent]',
    '"imaging_results": [every existing study, unchanged, each with an "indication"]',
)


def _admission_brief(event: Dict[str, Any]) -> str:
    """What the ward would have done through this stay, as instructions for this encounter."""
    meta = event["metadata"]
    setting, severity = meta.get("setting", ""), meta.get("severity", "")
    named = " ".join(str(entry.get("name") or "") for entry in meta.get("diagnoses") or [])
    problem = f"{meta.get('linked_condition')} {named}"
    fewest, most = stay_nights(setting, severity, problem)
    rounds = observation_times(setting, severity)
    protocol, serial = monitoring_for(problem)
    lines = [f"- the stay lasted between {fewest} and {most} nights; choose one and be consistent with it",
             f"- observations were taken at {', '.join(rounds)} each day",
             f"- chart every one of those rounds for days 1 and 2, when the patient was least stable, and "
             f"the {rounds[0]} and {rounds[len(rounds) // 2]} rounds for each day after that",
             "- the arrival observations given above are day 1 at the first of those times, unchanged"]
    if event["note"].get("note_type") == OPERATIVE_NOTE:
        lines.append(f"- recovery observations were closer for the first hours: {', '.join(RECOVERY_TIMES)}")
        lines.append("- the operative log records findings, procedure, blood loss, drains and closure")
    lines.append("- investigations repeated through the stay, each entry carrying the day it was taken:")
    lines += [f"    * {panel}: {cadence} -- the series should show {trend}" for panel, cadence, trend in serial]
    if protocol:
        lines.append(f"- what the team watched: {protocol.watch}")
    lines.append("- the daily course names each day and says what changed and why")
    lines.append("- where the note has an observations field, read the chart back in it: the range the "
                 "observations moved through and the day the patient turned, not the fact that a chart "
                 "was kept")
    lines.append("- the numbers are this patient's own. Two patients of the same age with the same "
                 "illness do not produce the same chart, so do not reach for round or textbook values")
    if event["note"].get("note_type") == DISCHARGE_NOTE:
        lines += list(DISCHARGE_BRIEF)
    return "\n".join(lines)


def request_for(patient: Dict[str, Any], event: Dict[str, Any], events: List[Dict[str, Any]],
                seed: Dict[str, Any]) -> Dict[str, Any]:
    """The batch request that refines one encounter.

    Args:
        patient: The patient's biodata entry.
        event: The encounter to refine.
        events: The patient's encounters, read for the earlier course.
        seed: The patient's session-seed entry, read for what was discussed in chat.

    Returns:
        One line of the batch input file.
    """
    meta, note = event["metadata"], event["note"]
    social = patient.get("sociocultural") or {}
    admission = is_admission(event)
    blocks = [
        "PATIENT\n" + json.dumps({
            "name": patient.get("name"), "age": patient.get("age"), "sex": patient.get("sex"),
            "nationality": patient.get("nationality"), "language": patient.get("language"),
            "occupation": patient.get("occupation"), "weight_kg": patient.get("weight_kg"),
            "height_cm": patient.get("height_cm"), "problem_list": patient.get("medical_conditions"),
            "pregnancy_status": patient.get("pregnancy_status"),
            "who_is_consulting": patient.get("consultation_type"),
            "health_literacy": patient.get("health_literacy"), "insured": patient.get("has_insurance"),
            "household": social.get("household_structure"), "income": social.get("socioeconomic_status"),
            "km_to_facility": social.get("distance_to_nearest_facility_km"),
            "traditional_medicine": social.get("traditional_medicine_use"),
        }, ensure_ascii=False, indent=1),
        "THE ENCOUNTER (established; not yours to change)\n" + json.dumps({
            "when": meta.get("date_offset"), "setting": meta.get("setting"),
            "severity": meta.get("severity"), "acuity": meta.get("acuity"),
            "condition": meta.get("linked_condition"), "diagnoses": meta.get("diagnoses"),
            "note_type": note.get("note_type"), "clinician": note.get("author_role"),
            "observations_on_arrival": event.get("vitals"),
            "laboratory_already_recorded": event.get("lab_results"),
            "imaging_already_recorded": event.get("imaging_results"),
            "medication_orders": event.get("medications"),
        }, ensure_ascii=False, indent=1),
        "THE NOTE AS IT STANDS (keep its clinical content; write it properly)\n"
        + json.dumps(note.get("note") or {}, ensure_ascii=False, indent=1),
        "THIS PATIENT'S EARLIER COURSE\n" + "\n".join(f"- {line}" for line in _prior_course(events, meta["event_index"])),
        "WHAT THIS PATIENT ASKED THE CHAT SERVICE ABOUT THIS VISIT (context, not to be quoted)\n"
        + "\n".join(f"- {brief}" for brief in _linked_segments(seed, meta["event_index"])),
        f"WHOSE NOTE THIS IS\n- {note.get('author_role', {}).get('specialty')}, who documents: "
        f"{cadre_habit(note.get('author_role', {}).get('specialty', ''))}\n"
        f"- lay it out as: {_note_shape(meta['mrn_no'], meta['event_index'])}",
    ]
    if admission:
        blocks.append("WHAT THE RECORD IS MISSING\n" + _admission_brief(event))
    blocks.append("RETURN\n" + "\n".join(f"- {line}" for line in (ADMISSION_RETURN if admission else VISIT_RETURN)))
    blocks.append("\n".join(FIXED_RULES))
    return {"custom_id": f"{meta['mrn_no']}:{meta['event_index']}",
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": "\n\n".join(blocks)}]}
