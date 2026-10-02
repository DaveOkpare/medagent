"""
Finds the visits a conversation implies and the record never held.

Four things point at the same missing thing. A segment that sends the patient to hospital as a
life-threatening emergency, with no visit in the record within a fortnight. A severe presentation whose
only cited visit is a routine review years earlier. A presentation that presupposes something the
record never records -- somebody asking about prosthetic care who was never amputated. And a long-term
condition on the problem list that no visit ever records, which leaves a woman whose record holds every
complication of sickle cell disease and never once names it as the diagnosis. In each case something
happened and nothing was written down, and the answer is the same: write the visit.

This module decides which episodes those are, what event index and date each new visit takes, and
which segment should cite it. It writes nothing clinical -- the plan and the note are asked for from
the model, so no encounter content is drawn from a template.
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

import clinical_rules as rules
import semantic_checks as checks

from schema.EMR import MAX_EVENT_INDEX

# A hospital visit happens the day the ambulance is called, or the next day where the account has the
# person set off in the evening.
DAYS_AFTER_THE_CALL = (0, 1)
# A missing interim visit for a severe presentation sits a season before it, not on the day: the point
# is that the record has nothing recent, and a visit some weeks earlier is what it should hold.
DAYS_BEFORE_A_PRESENTATION = 45
# A presentation that asks about living with something done to the patient, and what the record has to
# hold for the question to make sense. Rehabilitation after an amputation presupposes the amputation.
PRESUPPOSED_BY = (
    (re.compile(r"amputee|prosthe|stump|limb loss|landmine|blast injury", re.I),
     re.compile(r"amput|prosthe|stump|limb loss", re.I)),
)
# The presupposed procedure sits well before the conversation that looks back on it.
DAYS_BEFORE_A_REHABILITATION = 240
# A condition the record has managed for years was diagnosed before the visits that manage it, so the
# visit that names it sits before the earliest one on file.
DAYS_BEFORE_THE_EARLIEST_VISIT = 120
# Unless the conversations are what raised it. A patient who brings a condition to the assistant has
# been diagnosed shortly before, not years earlier: dating it from the earliest visit instead put one
# first diagnosis eight years before the chart opened, which is outside the record it has to sit in.
DAYS_BEFORE_THE_FIRST_CHAT_ABOUT_IT = 30
# A visit that exists to record a long-term condition is a review of it, not an emergency.
A_REVIEW = "Moderate"


@dataclass(frozen=True)
class Episode:
    """One emergency the record has no visit for, and the visit that will answer it."""

    mrn: str
    segment_nodes: Tuple[str, ...]
    condition: str
    severity: str
    account: str
    event_index: int
    date_offset: str

    def as_brief(self) -> Dict[str, Any]:
        """The episode as the plan prompt is told about it."""
        return {"event_index": self.event_index, "planned_date_offset": self.date_offset,
                "condition": self.condition, "severity": self.severity,
                "what_the_conversation_says": self.account}


def episodes_by_patient(patients: Dict[str, Dict[str, Any]], emr: Dict[str, Any],
                        seeds: Dict[str, Any]) -> Dict[str, List[Episode]]:
    """Every patient's missing emergency visits, keyed by record number.

    A patient whose plan has no room left under the event-index ceiling gets the episodes that fit and
    no more; the rest are left for the pass that scales a patient's burden back.

    Args:
        patients: The cohort's patients, keyed by record number.
        emr: The cohort's encounters, keyed by record number.
        seeds: The cohort's session seeds, keyed by record number.

    Returns:
        Record number to the episodes needing a visit, oldest first.
    """
    found: Dict[str, List[Episode]] = {}
    for mrn, patient in patients.items():
        record = checks.build_record(patient, emr.get(mrn) or [], seeds.get(mrn) or {})
        wanted = sorted(_unrecorded(record), key=lambda segment: segment.days)
        episodes = list(_planned(mrn, patient, wanted))
        episodes += list(_for_unrecorded_conditions(mrn, patient, record, episodes))
        if episodes:
            found[mrn] = episodes
    return found


def _for_unrecorded_conditions(mrn: str, patient: Dict[str, Any], record: checks.PatientRecord,
                               already: List[Episode]) -> Iterator[Episode]:
    """An episode for each long-term condition the problem list holds and no visit records.

    Args:
        mrn: The patient's record number.
        patient: The patient's biodata entry, read for the visits already planned.
        record: The patient as the viewer reads them.
        already: The episodes planned for this patient already, so the numbering continues.

    Yields:
        One episode per unrecorded condition, dated before whatever first raised it.
    """
    planned = patient.get("expected_event_timeline") or []
    taken = max([item.get("event_index") or 0 for item in planned]
                + [episode.event_index for episode in already], default=0)
    earliest = min((visit.days for visit in record.encounters), default=0.0)
    for finding in checks.check_listed_conditions_unseen(record, checks.CohortContext()):
        taken += 1
        if taken > MAX_EVENT_INDEX:
            return
        condition = _condition_named(finding.message, record)
        yield Episode(mrn=mrn, segment_nodes=(), condition=condition, severity=A_REVIEW,
                      account=f"The problem list has carried {condition} for years and no visit on file "
                              f"ever records it, though the record holds its complications.",
                      event_index=taken,
                      date_offset=_written(_diagnosed_before(condition, record, earliest)))


def _diagnosed_before(condition: str, record: checks.PatientRecord, earliest: float) -> float:
    """The day the visit recording a long-term condition belongs on.

    A condition the visits manage without ever naming was diagnosed before the chart opens. One the
    conversations keep raising was diagnosed shortly before the first of them, which is inside the
    record rather than years in front of it.

    Args:
        condition: The condition the visit will record.
        record: The patient as the viewer reads them.
        earliest: How many days ago the earliest visit on file was.

    Returns:
        How many days ago the new visit should be dated.
    """
    raised = [segment.days for segment in record.segments
              if checks.same_condition(condition, segment.condition or "")]
    # The viewer counts days backwards, so the earliest conversation is the smallest number and the
    # visit sits further back still.
    if raised:
        return min(raised) - DAYS_BEFORE_THE_FIRST_CHAT_ABOUT_IT
    return earliest - DAYS_BEFORE_THE_EARLIEST_VISIT


def _condition_named(message: str, record: checks.PatientRecord) -> str:
    """Which of the patient's listed conditions a finding is about."""
    return next((condition for condition in record.conditions if f"'{condition}'" in message),
                record.conditions[0] if record.conditions else "")


def _unrecorded(record: checks.PatientRecord) -> List[checks.Segment]:
    """The segments of one patient whose episode the record does not hold a visit for."""
    dispatched = [segment for segment in record.segments if _dispatched_without_a_visit(record, segment)]
    stale = [segment for segment in record.segments if _rests_on_a_stale_baseline(record, segment)]
    presupposed = [segment for segment in record.segments if _presupposes_what_is_absent(record, segment)]
    wanted = dispatched + stale + presupposed
    return list({segment.node: segment for segment in wanted}.values())


def _presupposes_what_is_absent(record: checks.PatientRecord, segment: checks.Segment) -> bool:
    """Whether this presentation asks about something the record never records happening.

    A care plan for living with an amputation presupposes it exactly as a first presentation does, and
    so does a conversation looking back on the operation, so every segment about the patient's own
    problem counts here rather than presentations alone. A question about it counts too where the
    problem list carries the condition, which is what makes the question the patient's own rather
    than somebody asking in general.

    Only the encounters are read for the evidence. Reading the problem list as well defeated the
    check: a patient listed with "Conflict-related limb loss" satisfied a search for `limb loss`
    from the list alone, so four patients whose charts record no amputation looked as though they did.
    The list naming it is the premise of the question, not the record of the operation.

    Args:
        record: The patient as the viewer reads them.
        segment: The segment in question.

    Returns:
        Whether the thing it presupposes is absent from every encounter.
    """
    if segment.kind not in checks.OWN_PROBLEM_KINDS and not _asks_about_their_own(record, segment):
        return False
    recorded = " ; ".join([visit.diagnosis_text for visit in record.encounters]
                          + [visit.note for visit in record.encounters])
    return any(asks.search(segment.condition) and not holds.search(recorded)
               for asks, holds in PRESUPPOSED_BY)


def _asks_about_their_own(record: checks.PatientRecord, segment: checks.Segment) -> bool:
    """Whether a question is about a condition this patient's own problem list carries."""
    return bool(segment.condition and segment.condition in record.conditions_text)


def _dispatched_without_a_visit(record: checks.PatientRecord, segment: checks.Segment) -> bool:
    """Whether an ambulance was called for this segment and nothing was written down."""
    window = rules.EMERGENCY_RECORD_WINDOW_DAYS
    if segment.kind not in checks.PRESENTING_KINDS or segment.days > -window:
        return False
    if not (segment.severity == checks.LIFE_THREATENING and segment.outcome == checks.EMERGENCY_DISPATCH):
        return False
    return not any(0 <= visit.days - segment.days <= window for visit in record.encounters)


def _rests_on_a_stale_baseline(record: checks.PatientRecord, segment: checks.Segment) -> bool:
    """Whether every visit this severe presentation cites is a stable one years old."""
    if segment.kind not in checks.PRESENTING_KINDS or segment.severity not in checks.EMERGENCY_SEVERITIES:
        return False
    cited = [visit for visit in map(record.encounter, segment.linked) if visit]
    return bool(cited) and all(visit.acuity.startswith(checks.STABLE_ACUITY_PREFIX)
                               and segment.days - visit.days > rules.STALE_BASELINE_DAYS
                               for visit in cited)


def _planned(mrn: str, patient: Dict[str, Any], segments: List[checks.Segment]):
    """One episode per event that fits under the event-index ceiling, oldest first.

    Several conversations about living with the same operation are one operation, so segments that
    presuppose the same thing share a visit and all of them cite it.
    """
    planned = patient.get("expected_event_timeline") or []
    next_index = max((item.get("event_index") or 0 for item in planned), default=0) + 1
    for together in _one_per_event(segments):
        if next_index > MAX_EVENT_INDEX:
            return
        earliest = together[0]
        yield Episode(mrn=mrn, segment_nodes=tuple(segment.node for segment in together),
                      condition=earliest.condition, severity=earliest.severity,
                      account=" | ".join(segment.details or segment.condition for segment in together),
                      event_index=next_index, date_offset=_offset_for(earliest))
        next_index += 1


def _one_per_event(segments: List[checks.Segment]) -> List[List[checks.Segment]]:
    """The segments grouped so that those presupposing one event share a visit.

    Args:
        segments: The patient's segments needing a visit, oldest first.

    Returns:
        One list per visit to write, each oldest first.
    """
    grouped: Dict[str, List[checks.Segment]] = {}
    for segment in segments:
        presupposed = next((asks.pattern for asks, _ in PRESUPPOSED_BY if asks.search(segment.condition)), None)
        grouped.setdefault(presupposed or segment.node, []).append(segment)
    return list(grouped.values())


def _offset_for(segment: checks.Segment) -> str:
    """When the missing visit happened, on the corpus's negative-days-ago scale.

    An ambulance call is answered the same day. A severe presentation with nothing recent behind it
    needs a visit some weeks earlier. A question about living with an amputation needs the amputation
    further back still, since rehabilitation follows months after the operation.
    """
    if any(asks.search(segment.condition) for asks, _ in PRESUPPOSED_BY):
        return _written(segment.days - DAYS_BEFORE_A_REHABILITATION)
    dispatched = segment.severity == checks.LIFE_THREATENING and segment.outcome == checks.EMERGENCY_DISPATCH
    if dispatched:
        return _written(segment.days + DAYS_AFTER_THE_CALL[0])
    return _written(segment.days - DAYS_BEFORE_A_PRESENTATION)


def _written(days: float) -> str:
    """A day on the record's negative-days-ago scale, as the corpus writes it."""
    return f"-{abs(int(round(days)))} days"
