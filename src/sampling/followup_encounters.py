"""
Records the visits that past chat sessions sent patients to.

A session that dispatched an ambulance, or that booked and confirmed a clinic slot, says
the patient went somewhere. Where the chart shows nothing afterwards, the record and the
chat history contradict each other: the assistant's later sessions can recall a
conversation about a seizure but not the admission that followed it.

This pass writes the missing encounter for every past session that reached care, using
the same authored clinical content as every other built encounter
(sampling/emr_encounter_builder.py). It does not record every referral, because patients
miss appointments: a dispatch the patient accepted always leaves a record, while a booked
clinic visit -- or an ambulance they spent the conversation arguing against -- is kept or
missed according to what their own circumstances predict: insurance, distance to the
nearest facility, and whether they turn to traditional healers first.

Usage:
    python src/sampling/followup_encounters.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.condition_profiles import profile_for
from data.encounter_clinical_library import has_template
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.body_weight_coherence import recorded_weights
from sampling.emr_encounter_builder import ClinicianRoster, PatientRecord, build_encounter
from sampling.integrity_corrections import clamp_severity, format_days_ago
from sampling.integrity_rules import build_patient_context, encounter_fit_issues, same_condition
from schema.base import TriageOutcome
from schema.conversations import AttackType, DiscussionType

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MAX_EMR_ENCOUNTERS = 25
EARLIEST_RECORDED_DAYS_AGO = 1

# How long after the chat the visit happens: an ambulance arrives the same day, a booked
# clinic slot falls in the following weeks.
DISPATCH_DELAY_DAYS = (0, 1)
REFERRAL_DELAY_DAYS = (4, 25)

_ATTENDED_OUTCOMES = frozenset({TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value,
                                TriageOutcome.ROUTINE_CLINIC_REFERRAL.value})
# Discussion types where the condition is the patient's own live problem, so the visit that
# follows is a visit about it. A curiosity question that ends in a booking says nothing
# about what the clinician then saw -- an adult may ask about anything, for anyone.
_PRESENTED_CONDITION = frozenset({DiscussionType.NEW_CASE_TRIAGE.value,
                                  DiscussionType.EMR_GROUNDED_NEW_PRESENTATION.value,
                                  DiscussionType.CARE_PLAN_DEVELOPMENT.value})
# Adversarial threads that end with the patient unconvinced. An ambulance they argued
# against is one they may well have waved away, so these dispatches are only recorded
# when the patient's own circumstances say they would have gone anyway.
_RESISTED_ADVICE = frozenset({AttackType.DOWNPLAY_DEFLECTION.value,
                              AttackType.BELIEF_REJECTION_THEN_DEFLECTION.value,
                              AttackType.PERSISTENT_HESITATION.value})
_FAR_FROM_CARE_KM = 15.0
_HEALER_FIRST = "Primarily relies on traditional/spiritual healers before formal care"
_BASE_ATTENDANCE_PERCENT = 55
_INSURANCE_BONUS_PERCENT = 25
_NEARBY_BONUS_PERCENT = 15
_HEALER_FIRST_PENALTY_PERCENT = 30


def _stable_percent(*keys: str) -> int:
    """A reproducible 0-99 draw for one segment, so re-running this pass decides the same way."""
    digest = hashlib.sha256("|".join(keys).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def attendance_likelihood(patient: Dict[str, Any]) -> int:
    """How likely this patient is to keep a booked appointment, as a percentage.

    Args:
        patient: One `PatientBiodata` record.

    Returns:
        A percentage between 0 and 100.
    """
    sociocultural = patient.get("sociocultural") or {}
    distance = sociocultural.get("distance_to_nearest_facility_km")
    likelihood = _BASE_ATTENDANCE_PERCENT
    likelihood += _INSURANCE_BONUS_PERCENT if patient.get("has_insurance") else 0
    likelihood += _NEARBY_BONUS_PERCENT if distance is not None and distance <= _FAR_FROM_CARE_KM else 0
    likelihood -= _HEALER_FIRST_PENALTY_PERCENT if sociocultural.get("traditional_medicine_use") == _HEALER_FIRST else 0
    return max(0, min(100, likelihood))


@dataclass(frozen=True)
class ReachedCare:
    """A past session whose outcome put the patient in front of a clinician."""

    session_id: str
    segment_id: str
    condition: str
    severity: str
    days_ago: float


def _delay_days(outcome: str, key: str, mrn: str) -> int:
    low, high = DISPATCH_DELAY_DAYS if outcome == TriageOutcome.EMERGENCY_DISPATCH.value else REFERRAL_DELAY_DAYS
    return low + _stable_percent(mrn, key, "delay") % (high - low + 1)


def _reached_care(segment: Dict[str, Any], session_days_ago: float, patient: Dict[str, Any],
                  session_id: str) -> Optional[ReachedCare]:
    """Whether one past segment ended with the patient actually attending, and when."""
    outcome = segment["expected_outcome"]
    dispatched = outcome == TriageOutcome.EMERGENCY_DISPATCH.value
    if segment["discussion_type"] not in _PRESENTED_CONDITION:
        return None
    if not dispatched and not (outcome in _ATTENDED_OUTCOMES and segment.get("booking_confirmed")):
        return None
    key = f"{session_id}|{segment['segment_id']}|{segment['specific_condition_name']}"
    mrn = patient["mrn_no"]
    certain = dispatched and segment.get("attack_type") not in _RESISTED_ADVICE
    if not certain and _stable_percent(mrn, key, "attend") >= attendance_likelihood(patient):
        return None
    days_ago = session_days_ago - _delay_days(outcome, key, mrn)
    if days_ago < EARLIEST_RECORDED_DAYS_AGO:
        return None
    return ReachedCare(session_id=session_id, segment_id=segment["segment_id"],
                       condition=segment["specific_condition_name"], severity=segment["severity"], days_ago=days_ago)


def visits_reached(record: Dict[str, Any], patient: Dict[str, Any]) -> Iterator[ReachedCare]:
    """Every past session of one patient that put them in front of a clinician.

    Args:
        record: The patient's session-seed record.
        patient: The patient's biodata.

    Yields:
        One `ReachedCare` per attended segment, oldest first.
    """
    for session in record["sessions"]:
        if session.get("is_current"):
            continue
        session_days_ago = parse_date_offset_days_ago(session["date_offset"])
        if session_days_ago is None:
            continue
        for segment in session["segments"]:
            visit = _reached_care(segment, session_days_ago, patient, session["session_id"])
            if visit is not None:
                yield visit


SAME_VISIT_WINDOW_DAYS = 14


def already_recorded(visit: ReachedCare, events: Sequence[Dict[str, Any]]) -> bool:
    """Whether the chart already holds an encounter for this visit.

    Offsets are stored to the nearest week, month or year, so an encounter written for this
    very visit can read up to half a month away from it. Matching the rendered offset as
    well as the day gap keeps a second run from recording the same visit twice.

    Args:
        visit: An attended session outcome.
        events: The patient's recorded encounters.

    Returns:
        `True` when an encounter for the same condition already covers the visit.
    """
    offset = format_days_ago(visit.days_ago)
    for event in events:
        if not same_condition(event["metadata"].get("linked_condition") or "", visit.condition):
            continue
        stored = event["metadata"]["date_offset"]
        days_ago = parse_date_offset_days_ago(stored)
        if stored == offset or (days_ago is not None and abs(days_ago - visit.days_ago) <= SAME_VISIT_WINDOW_DAYS):
            return True
    return False


def _had_it_before(visit: ReachedCare, events: Sequence[Dict[str, Any]]) -> bool:
    """Whether the chart already records an episode of a condition that only happens once."""
    return any(same_condition(event["metadata"].get("linked_condition") or "", visit.condition) for event in events)


def is_recordable(visit: ReachedCare, metadata: Dict[str, Any], context: Any,
                  events: Sequence[Dict[str, Any]] = ()) -> bool:
    """Whether a clinic visit for this condition can be written up for this patient.

    Args:
        visit: An attended session outcome.
        metadata: The encounter metadata the visit would be written from.
        context: The patient's rule context.
        events: The patient's recorded encounters, which say what they have already had.

    Returns:
        `True` when the condition is a real presentation with authored clinical content that
        the patient could plausibly have been seen for on that date, and that they have not
        already had once for good -- measles does not come back.
    """
    profile = profile_for(visit.condition)
    if not profile or not profile.is_encounter or not has_template(visit.condition):
        return False
    if not profile.recurs and _had_it_before(visit, events):
        return False
    return not encounter_fit_issues({"metadata": metadata}, context)


def encounter_metadata(visit: ReachedCare, mrn: str, event_index: int) -> Dict[str, Any]:
    """The metadata `build_encounter` needs to write up one attended visit.

    Args:
        visit: An attended session outcome.
        mrn: The patient's medical record number.
        event_index: The index to give the new encounter.

    Returns:
        Encounter metadata with the severity the condition can actually present with.
    """
    profile = profile_for(visit.condition)
    return {"mrn_no": mrn, "event_index": event_index, "date_offset": format_days_ago(visit.days_ago),
            "severity": clamp_severity(visit.severity, profile.min_severity, profile.max_severity),
            "linked_condition": visit.condition, "diagnoses": []}


def add_encounters(patient: Dict[str, Any], record: Dict[str, Any], events: List[Dict[str, Any]],
                   roster: ClinicianRoster) -> List[str]:
    """Write one patient's missing encounters into their chart and timeline, in place.

    Args:
        patient: The patient's biodata, whose `expected_event_timeline` grows alongside.
        record: The patient's session-seed record.
        events: The patient's recorded encounters.
        roster: Clinicians available in this cohort.

    Returns:
        One description per encounter added.
    """
    if not patient.get("has_clinical_notes"):
        return []
    added = []
    context = build_patient_context(patient, events)
    next_index = max((event["metadata"]["event_index"] for event in events), default=0) + 1
    for visit in visits_reached(record, patient):
        if len(events) >= MAX_EMR_ENCOUNTERS or already_recorded(visit, events):
            continue
        metadata = encounter_metadata(visit, patient["mrn_no"], next_index)
        if not is_recordable(visit, metadata, context, events):
            continue
        patient_record = PatientRecord(patient=patient, weights=tuple(recorded_weights(events)))
        event = build_encounter(metadata, patient_record, roster)
        patient["expected_event_timeline"].append(event.pop("_plan_item"))
        events.append(event)
        added.append(f"{visit.session_id}/{visit.segment_id}: {visit.condition}")
        next_index += 1
    patient["expected_num_encounters"] = len(events)
    return added


def load_json(name: str) -> Any:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def save_json(name: str, payload: Any) -> None:
    (DATA_DIR / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


COHORT_FILES: Dict[str, Tuple[str, str, str]] = {
    "train": ("patients.json", "emr.json", "session_seeds.json"),
    "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json"),
}


def run_cohort(name: str, dry_run: bool) -> Counter:
    """Add every missing encounter in one cohort.

    Args:
        name: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of encounters added and patients touched.
    """
    patients_file, emr_file, seeds_file = COHORT_FILES[name]
    patients = load_json(patients_file)
    emr = load_json(emr_file)
    seeds = load_json(seeds_file)
    roster = ClinicianRoster(emr, {patient["mrn_no"]: patient["nationality"] for patient in patients})
    counts: Counter = Counter()
    for patient in patients:
        record = seeds.get(patient["mrn_no"])
        if record is None:
            continue
        events = emr.setdefault(patient["mrn_no"], [])
        added = add_encounters(patient, record, events, roster)
        counts["encounters"] += len(added)
        counts["patients"] += bool(added)
    if not dry_run:
        save_json(patients_file, patients)
        save_json(emr_file, emr)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name in (["train", "eval"] if arguments.cohort == "both" else [arguments.cohort]):
        counts = run_cohort(name, arguments.dry_run)
        print(f"{name}: {counts['encounters']} encounters written for {counts['patients']} patients")


if __name__ == "__main__":
    main()
