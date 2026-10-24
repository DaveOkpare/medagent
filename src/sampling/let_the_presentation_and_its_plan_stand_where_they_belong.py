"""
Takes the admission out of the citations of the thirty-nine conversations that caused it, and
grades four hundred and five care plans as the care plans they are.

Two faults, both about a conversation claiming something the record beside it denies.

Thirty-nine presentations are dated inside an inpatient or intensive-care admission and cite it.
Every one of them ends in an urgent referral or an ambulance, so every one of them *caused* that
admission: the visit is its outcome, and the corpus's own rule is that a conversation comes first,
the admission after, and the conversation does not cite it -- citing it hands the assistant a
record that does not exist yet at the moment it is answering.

So each is dated a day or two before the admission arrived, bounded by the conversation before it
so the record keeps its order, and the admission comes out of its citations. Eighteen have an
earlier visit for the same problem -- which is what a presentation "contextually grounded in a past
visit" is grounded in -- and take the most recent of them instead. The other twenty-one have none,
so the segment reads as the plain new presentation it is, with its brief rebuilt around that.

Four hundred and five collaborative care conversations are graded life-threatening and end in a
routine clinic referral. A hundred and twenty of them are filed as a stable routine follow-up at
the same time, which is a contradiction on its face: a lifestyle-change programme worked out over
weeks is not a conversation that "should read as urgent/frightening from the first message", which
is what the brief tells the user agent when the field says life-threatening. The corpus's own grid
for these conversations pairs a routine referral with Moderate five hundred and sixty-three times
and with Severe two hundred and twenty-seven, so each takes the one its own acuity supports:
Severe where something is evolving or decompensating, Moderate where the visit is a routine
follow-up. The gravity of the illness is unchanged -- it is the urgency of this conversation that
was overstated -- and the brief's severity clause is rewritten from the field.

Usage:
    python src/sampling/let_the_presentation_and_its_plan_stand_where_they_belong.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "viz"))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago
from sampling.add_segment_details import build_segment_details
import semantic_checks as checks

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

# A visit the patient was kept in, which takes days and cannot be told apart from a chat dated to
# the same month.
A_WARD = ("Inpatient Ward", "ICU / Intensive Care", "Surgical Inpatient Ward / Operating Room")
# How long a stay lasted where the record does not say.
A_STAY_LASTS = 5
# The conversations that bring a problem rather than look back on one.
A_PRESENTATION = ("New Case Presentation", "New Presentation")
# The one that claims to be read against a past visit, and the plain one it becomes without it.
IT_IS_GROUNDED_IN_A_PAST_VISIT = ("New Presentation Contextually Grounded in a Past EMR "
                                  "Visit/Admission (e.g. 'it's back like last time')")
IT_IS_A_PLAIN_PRESENTATION = "New Case Presentation -> Triage -> Recommendation/Booking"

A_CARE_PLAN = "Collaborative Care"
AN_EMERGENCY_IS_CLAIMED = "Life Threatening"
# What a care plan carries instead, by whether anything is moving. Both are gradings the corpus
# already pairs with a routine clinic referral, five hundred and sixty-three times and two
# hundred and twenty-seven.
A_ROUTINE_FOLLOW_UP_IS = "Moderate"
SOMETHING_IS_EVOLVING_IS = "Severe"
NOTHING_IS_MOVING = "Chronic - Stable / Routine Follow-up"
# How long before the admission the conversation that sent them happened, and how it is written.
A_DAY_OR_TWO_BEFORE = 2.0
AS_IT_READS = "-{days:.0f} days"
# A conversation already dated this far before the arrival needs no moving.
IT_IS_ALREADY_BEFORE = 1.0
# How far into a stay a conversation has to fall before it is one held from the ward. A chat dated
# on the arrival day itself is the chat that brought the patient in, which is the one record a
# severe presentation should be resting on, so it keeps its citation.
A_CHAT_FROM_THE_WARD_IS_AFTER_ARRIVAL = 0.0


def _when(offset: Any) -> float:
    """How many days ago something happened, as a positive number."""
    return abs(days_ago(str(offset or "")) or 0.0)


def the_stays_of(encounters: Sequence[Dict[str, Any]]) -> Dict[int, float]:
    """How many days each admission in one record ran for, by event index.

    Args:
        encounters: The record's visits.

    Returns:
        The arrival day of every admission, by event index. Only visits the patient was kept in.
    """
    return {encounter["metadata"]["event_index"]: _when(encounter["metadata"]["date_offset"])
            for encounter in encounters
            if encounter["metadata"].get("setting") in A_WARD}


def the_admission_it_produced(session: Dict[str, Any], segment: Dict[str, Any],
                              encounters: Sequence[Dict[str, Any]]) -> List[int]:
    """The admissions a presentation cites that it is itself dated inside.

    Args:
        session: The session the segment belongs to, for its date.
        segment: The segment.
        encounters: The record's visits.

    Returns:
        The event indices, empty where the segment cites none.
    """
    if not str(segment.get("discussion_type") or "").startswith(A_PRESENTATION):
        return []
    when = _when(session.get("date_offset"))
    nights = {encounter["metadata"]["event_index"]: encounter.get("length_of_stay_days")
              for encounter in encounters}
    stays = the_stays_of(encounters)
    return [index for index in segment.get("linked_emr_event_indices") or []
            if index in stays
            and A_CHAT_FROM_THE_WARD_IS_AFTER_ARRIVAL < stays[index] - when
            <= (nights.get(index) or A_STAY_LASTS)]


def the_earlier_visit_for(view: Any, segment: Dict[str, Any], when: float,
                          produced: Sequence[int]) -> Optional[int]:
    """The most recent visit before a presentation that is about the same problem.

    An admission the conversation is dated inside is not a candidate however early it began. It
    started before the chat and ends after it, which is the whole fault being repaired.

    Args:
        view: The viewer's assembled record.
        segment: The segment.
        when: How many days ago the conversation happened.
        produced: The admissions this conversation produced, which are not candidates.

    Returns:
        The visit's event index, or `None` where the record holds none.
    """
    topic = str(segment.get("specific_condition_name") or "")
    # The visit's own condition is read beside its coded diagnoses, because the two can disagree:
    # a visit filed under "Migraine" is coded "Cervicogenic headache with migrainous features",
    # which shares no word with the topic. `check_new_but_recorded` reads the condition, so a
    # presentation read only against the diagnosis text was demoted to a new case while the record
    # held the visit that grounds it.
    candidates = [visit for visit in view.encounters
                  if abs(visit.days) > when and visit.index not in produced
                  and (checks.same_condition(topic, visit.diagnosis_text)
                       or checks.same_condition(topic, visit.condition))]
    return max(candidates, key=lambda visit: visit.days).index if candidates else None


def the_session_dated_before(record: Dict[str, Any], session: Dict[str, Any],
                             encounters: Sequence[Dict[str, Any]],
                             produced: Sequence[int]) -> int:
    """Date one conversation a day or two before the admission it sent the patient to, in place.

    The move is bounded by the conversation before it in the record, so a patient's conversations
    keep the order their dates describe, and by every visit the session's own segments cite, so it
    never lands before a record it reads. Where there is no room, the conversation stays and
    nothing is claimed about it beyond the citation coming off.

    Args:
        record: The patient's conversations, whose order bounds the move.
        session: The session, corrected in place.
        encounters: The record's visits.
        produced: The admissions this conversation produced.

    Returns:
        `1` where the date changed, `0` otherwise.
    """
    stays = the_stays_of(encounters)
    arrived = max((stays[index] for index in produced if index in stays), default=None)
    if arrived is None:
        return 0
    held = _when(session.get("date_offset"))
    if held >= arrived + IT_IS_ALREADY_BEFORE:
        return 0
    sessions = record.get("sessions") or []
    position = sessions.index(session) if session in sessions else 0
    # The list runs from the most distant conversation to the most recent, so the one before this
    # is further back and the one after is nearer today. The move has to stay between them.
    before = min((_when(one.get("date_offset")) for one in sessions[:position]), default=None)
    after = max((_when(one.get("date_offset")) for one in sessions[position + 1:]), default=None)
    wanted = arrived + A_DAY_OR_TWO_BEFORE
    if before is not None and wanted >= before:
        return 0
    if after is not None and wanted <= after:
        return 0
    # Every visit the session reads has to be behind it still.
    reads = {index for segment in session.get("segments") or []
             for index in segment.get("linked_emr_event_indices") or []} - set(produced)
    behind = {encounter["metadata"]["event_index"]: _when(encounter["metadata"]["date_offset"])
              for encounter in encounters}
    if any(behind.get(index, 0.0) < wanted for index in reads):
        return 0
    session["date_offset"] = AS_IT_READS.format(days=wanted)
    return 1


def the_visit_that_already_records_it(view: Any, segment: Dict[str, Any],
                                      session: Dict[str, Any]) -> Optional[Any]:
    """The earlier visit that already records what a presentation calls new.

    The viewer's own predicates decide it, because the viewer is what judges the result: an episode
    the chat is still inside, and a problem that is the same problem rather than an acute event
    belonging to a standing illness. Reading only "is there an earlier visit for this condition"
    instead claimed two hundred and thirty-eight presentations were not new, where almost all of
    them are a fresh episode of something the patient has had before.

    Args:
        view: The viewer's assembled record.
        segment: The segment.
        session: The conversation it belongs to, which carries the identifier the node is built from.

    Returns:
        The visit, or `None`.
    """
    wanted = f"S{session.get('session_id')}:{segment.get('segment_id')}"
    named = next((held for held in view.segments if str(held.node).endswith(wanted)), None)
    if named is None or named.kind is not checks.SegmentKind.NEW_CASE:
        return None
    return next((visit for visit in view.encounters
                 if visit.days < named.days - 1 and checks._still_current(visit, named)
                 and checks._same_problem(named.condition, visit.condition)), None)


def the_grounding_restored(view: Any, segment: Dict[str, Any], session: Dict[str, Any],
                           patient: Dict[str, Any], held: Dict[Any, Any],
                           sessions: Dict[str, Any]) -> int:
    """Ground a plain presentation in the earlier visit its own record already holds, in place.

    This is the inverse of the demotion below, and it is here because the two decide the same
    thing. A conversation cannot present a problem as new when the chart holds a visit for it: one
    eval segment opened "a new, previously-unreported problem: Migraine" seven months after the
    visit filed under migraine, which is what `check_new_but_recorded` reads.

    Args:
        view: The viewer's assembled record.
        segment: The segment, corrected in place.
        session: The conversation it belongs to.
        patient: The patient.
        held: The planned timeline, keyed by visit number.
        sessions: The record's conversations, keyed by identifier.

    Returns:
        `1` where the segment was grounded, `0` otherwise.
    """
    if str(segment.get("discussion_type")) != IT_IS_A_PLAIN_PRESENTATION:
        return 0
    held_already = the_visit_that_already_records_it(view, segment, session)
    if held_already is None:
        return 0
    earlier = held_already.index
    segment["discussion_type"] = IT_IS_GROUNDED_IN_A_PAST_VISIT
    segment["linked_emr_event_indices"] = sorted(
        set(segment.get("linked_emr_event_indices") or []) | {earlier})
    segment["details"] = build_segment_details(segment, patient, session, held, sessions)
    # The conversation's themes are the kinds its segments hold, so they follow the kind.
    session["themes"] = sorted({str(held_segment.get("discussion_type"))
                                for held_segment in session.get("segments") or []
                                if held_segment.get("discussion_type")})
    return 1


def the_citation_settled(patient: Dict[str, Any], encounters: Sequence[Dict[str, Any]],
                         record: Dict[str, Any]) -> Dict[str, int]:
    """Take the admission a presentation produced out of its citations, in place.

    Args:
        patient: The patient.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        A count per repair.
    """
    view = checks.build_record(patient, list(encounters), record)
    held = {entry.get("event_index"): entry
            for entry in patient.get("expected_event_timeline") or []}
    sessions = {str(session.get("session_id")): session
                for session in record.get("sessions") or []}
    counted = {"a presentation repointed to the visit it is read against": 0,
               "a presentation left ungrounded, and read as the plain one it is": 0,
               "a presentation grounded in the visit its record already holds": 0}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            produced = the_admission_it_produced(session, segment, encounters)
            if not produced:
                grounded = the_grounding_restored(view, segment, session, patient, held, sessions)
                counted["a presentation grounded in the visit its record already holds"] += grounded
                continue
            when = _when(session.get("date_offset"))
            earlier = the_earlier_visit_for(view, segment, when, produced)
            moved = the_session_dated_before(record, session, encounters, produced)
            counted["a conversation dated before the admission it sent them to"] = counted.get(
                "a conversation dated before the admission it sent them to", 0) + moved
            cited = [index for index in segment.get("linked_emr_event_indices") or []
                     if index not in produced]
            if earlier is not None:
                segment["linked_emr_event_indices"] = sorted(set(cited) | {earlier})
                counted["a presentation repointed to the visit it is read against"] += 1
            else:
                segment["linked_emr_event_indices"] = sorted(cited)
                if str(segment.get("discussion_type")) == IT_IS_GROUNDED_IN_A_PAST_VISIT:
                    segment["discussion_type"] = IT_IS_A_PLAIN_PRESENTATION
                counted["a presentation left ungrounded, and read as the plain one it is"] += 1
            segment["details"] = build_segment_details(segment, patient, session, held, sessions)
    return counted


def the_grade_a_care_plan_carries(segment: Dict[str, Any]) -> str:
    """What a care-planning conversation is graded, by whether anything is moving.

    Args:
        segment: The segment.

    Returns:
        The severity it should carry.
    """
    return (A_ROUTINE_FOLLOW_UP_IS if str(segment.get("acuity")) == NOTHING_IS_MOVING
            else SOMETHING_IS_EVOLVING_IS)


def the_care_plans_graded(patient: Dict[str, Any], record: Dict[str, Any]) -> int:
    """Grade one record's care plans as care plans, in place.

    Args:
        patient: The patient.
        record: Their conversations, corrected in place.

    Returns:
        How many segments changed.
    """
    held = {entry.get("event_index"): entry
            for entry in patient.get("expected_event_timeline") or []}
    sessions = {str(session.get("session_id")): session
                for session in record.get("sessions") or []}
    changed = 0
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if not str(segment.get("discussion_type") or "").startswith(A_CARE_PLAN):
                continue
            if segment.get("severity") != AN_EMERGENCY_IS_CLAIMED:
                continue
            segment["severity"] = the_grade_a_care_plan_carries(segment)
            segment["details"] = build_segment_details(segment, patient, session, held, sessions)
            changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's presentations and care plans."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        record = seeds.get(mrn) or {}
        for name, how_many in the_citation_settled(
                patient, emr.get(mrn) or [], record).items():
            counted[name] = counted.get(name, 0) + how_many
        graded = the_care_plans_graded(patient, record)
        if graded:
            counted["a care plan graded as the care plan it is"] = counted.get(
                "a care plan graded as the care plan it is", 0) + graded
    counted = {name: how_many for name, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let the presentation and its plan stand where they belong."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
