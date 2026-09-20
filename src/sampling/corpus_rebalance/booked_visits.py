"""
Records the clinic visit that a confirmed booking in a past chat led to.

When a patient presented months ago, was referred, and the assistant got the appointment
booked and confirmed, the visit itself belongs in the record -- otherwise the corpus holds
conversations that end "your appointment is booked for Tuesday" against a chart that never
shows a Tuesday. About a third of such chats already had their encounter; this fills in the
rest.

The visit is dated after the chat that booked it, by a wait that matches how urgently it was
referred, and written as a placeholder that `sampling/emr_encounter_builder.py` fills with
real clinical content on the integrity pass that follows.

Run this after `sampling/fix_session_integrity.py` has settled which chats end in a confirmed
booking, then run that pass again to write the new encounters' content.

Usage:
    python src/sampling/corpus_rebalance/booked_visits.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # -> src/

from data.condition_profiles import profile_for
from data.encounter_clinical_library import has_template
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.corpus_rebalance.cohort import Cohort, load_cohort, save_cohort
from sampling.integrity_corrections import clamp_severity, format_days_ago, stable_choice
from sampling.integrity_rules import (
    MAX_EMR_ENCOUNTERS,
    SAME_EPISODE_MAX_GAP_DAYS,
    PRESENTING_TYPES,
    build_patient_context,
    encounter_fit_issues,
    encounter_matches,
)
from schema.base import SeverityLevel, TriageOutcome

# How long after the chat the booked appointment actually happened, by how urgently it was
# referred. A routine referral waits for the next clinic day it can get; an urgent one does not.
WAIT_DAYS = {TriageOutcome.ROUTINE_CLINIC_REFERRAL.value: (7, 10, 14, 21),
             TriageOutcome.URGENT_PHYSICIAN_REFERRAL.value: (1, 2, 3)}
OLDEST_UNRECORDED_CHAT_DAYS = 30
PLACEHOLDER_ICD10 = "R69"


def record_booked_visits(cohort: Cohort) -> int:
    """Add the visit each confirmed past booking led to, for every patient who is missing it.

    Args:
        cohort: The cohort to add encounters to, updated in place.

    Returns:
        How many visits were recorded.
    """
    return sum(_record_for_patient(cohort, mrn) for mrn in list(cohort.seeds))


def _record_for_patient(cohort: Cohort, mrn: str) -> int:
    patient, events = cohort.patients[mrn], cohort.emr.setdefault(mrn, [])
    recorded = 0
    for session in cohort.seeds[mrn]["sessions"]:
        chat_days_ago = parse_date_offset_days_ago(session["date_offset"]) or 0.0
        if chat_days_ago <= OLDEST_UNRECORDED_CHAT_DAYS:
            continue
        for segment in session["segments"]:
            if len(events) >= MAX_EMR_ENCOUNTERS:
                return recorded
            visit = _visit_for(cohort, mrn, session, segment, chat_days_ago)
            if visit is None:
                continue
            events.append(visit)
            patient["expected_event_timeline"].append(_plan_stub(visit))
            recorded += 1
    return recorded


def _visit_for(cohort: Cohort, mrn: str, session: Dict[str, Any], segment: Dict[str, Any],
               chat_days_ago: float) -> Optional[Dict[str, Any]]:
    """The encounter this segment's confirmed booking implies, or `None` when it implies none."""
    condition = segment["specific_condition_name"]
    if not _booked_a_visit(segment) or not _can_be_recorded(condition):
        return None
    events = cohort.emr[mrn]
    offset = _visit_offset(chat_days_ago, WAIT_DAYS[segment["expected_outcome"]], mrn, segment["segment_id"])
    if offset is None:
        return None
    days_ago = parse_date_offset_days_ago(offset) or 0.0
    if _already_recorded(events, condition, chat_days_ago, days_ago):
        return None
    visit = _placeholder(mrn, condition, _next_index(events), offset, _severity_for(segment, condition))
    context = build_patient_context(cohort.patients[mrn], events)
    return None if encounter_fit_issues(visit, context) else visit


def _visit_offset(chat_days_ago: float, waits: Tuple[int, ...], *keys: str) -> Optional[str]:
    """The date offset of the booked visit: the first wait that lands it strictly after the chat.

    Offsets are stored rounded to whole weeks, months or years, so a short wait after an old
    chat can round back onto the chat's own offset -- which is honest, since the order of two
    events inside one month is not recorded either way. The waits are tried from a per-segment
    starting point until one lands on or after the chat, never before it.

    Args:
        chat_days_ago: How long ago the booking chat happened.
        waits: Plausible waits in days, shortest first.
        keys: Identifiers making the starting choice stable across runs.

    Returns:
        The offset string, or `None` when no plausible wait reads as later than the chat.
    """
    start = waits.index(stable_choice(waits, *keys))
    for step in range(len(waits)):
        days_ago = chat_days_ago - waits[(start + step) % len(waits)]
        offset = format_days_ago(days_ago)
        if 0 < days_ago and (parse_date_offset_days_ago(offset) or 0.0) <= chat_days_ago:
            return offset
    return None


def _already_recorded(events: List[Dict[str, Any]], condition: str, chat_days_ago: float,
                      visit_days_ago: float) -> bool:
    """Whether this booking's visit is on record, or writing it would duplicate an episode.

    Three things cover a booking. A matching encounter dated after the chat is the booked
    appointment itself. A matching encounter within four months of the intended date is the
    same episode -- several chats about one ongoing problem book into one course of care, not
    into three separate first visits. And for a condition that cannot happen twice, any earlier
    episode rules a second one out.

    Args:
        events: The patient's encounters.
        condition: The condition the chat was about.
        chat_days_ago: How long ago the booking chat happened.
        visit_days_ago: How long ago the visit would have been.

    Returns:
        `True` when no new encounter should be written.
    """
    episodes = [parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0
                for event in events if encounter_matches(event, condition)]
    if any(recorded < chat_days_ago for recorded in episodes):
        return True
    if episodes and not profile_for(condition).recurs:
        return True
    return any(abs(recorded - visit_days_ago) <= SAME_EPISODE_MAX_GAP_DAYS for recorded in episodes)


def _booked_a_visit(segment: Dict[str, Any]) -> bool:
    """A live presentation that ended in a referral the patient confirmed a booking for."""
    return (segment["discussion_type"] in PRESENTING_TYPES and segment["expected_outcome"] in WAIT_DAYS
            and bool(segment.get("booking_confirmed")))


def _can_be_recorded(condition: str) -> bool:
    """A clinic can record this condition and the builder has content to write for it."""
    profile = profile_for(condition)
    return profile is not None and profile.is_encounter and has_template(condition)


def _severity_for(segment: Dict[str, Any], condition: str) -> str:
    """The severity the visit records: what the patient described, inside what the condition presents with."""
    profile = profile_for(condition)
    reported = segment["severity"] if segment["severity"] != "N/A" else SeverityLevel.MILD.value
    return clamp_severity(reported, profile.min_severity, profile.max_severity)


def _next_index(events: List[Dict[str, Any]]) -> int:
    return max((event["metadata"]["event_index"] for event in events), default=0) + 1


def _placeholder(mrn: str, condition: str, event_index: int, offset: str, severity: str) -> Dict[str, Any]:
    """Encounter metadata for the builder to fill in, carrying only what the rules read."""
    return {"metadata": {"mrn_no": mrn, "event_index": event_index, "date_offset": offset,
                         "severity": severity, "linked_condition": condition,
                         "diagnoses": [{"name": condition, "icd10_code": PLACEHOLDER_ICD10}], "placeholder": True}}


def _plan_stub(visit: Dict[str, Any]) -> Dict[str, Any]:
    """A timeline row for the new visit, replaced wholesale once the encounter is built."""
    metadata = visit["metadata"]
    return {"event_index": metadata["event_index"], "planned_date_offset": metadata["date_offset"],
            "care_setting": "Outpatient Clinic", "severity": metadata["severity"],
            "acuity": "Acute / New Presentation", "is_condition_related": True,
            "linked_condition": metadata["linked_condition"],
            "encounter_summary": f"Attended the booked appointment for {metadata['linked_condition']}.",
            "key_highlights": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name in (["train", "eval"] if arguments.cohort == "both" else [arguments.cohort]):
        cohort = load_cohort(name)
        recorded = record_booked_visits(cohort)
        if not arguments.dry_run:
            save_cohort(cohort)
        print(f"{name}: recorded {recorded} visits for confirmed bookings "
              f"({sum(len(events) for events in cohort.emr.values())} encounters in all)")


if __name__ == "__main__":
    main()
