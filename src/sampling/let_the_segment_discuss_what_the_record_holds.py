"""Give a conversation a topic its own record can account for.

A conversation naming an illness nothing in the patient's record holds reads as a chat about
somebody else. The viewer does not catch all of them, because its `same_condition` matches on shared
words: "Severe Traumatic Brain Injury" matches "Severe Dehydration with Hypovolemic Shock" on
"severe" alone, so a head injury in a record with no head in it passes.

The topics here were read by hand. Each is moved to what the visit it cites is actually about, which
keeps the conversation, its date, its grading and its place in the session.

Usage:
    python src/sampling/let_the_segment_discuss_what_the_record_holds.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.add_segment_details import build_segment_details

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

# A presentation the record already holds, with the visit it should be read against. The corpus has
# a discussion type for exactly this -- a problem coming back the way it came before -- and the
# viewer reads a plain new presentation of an illness already on file as a contradiction.
IT_IS_GROUNDED_IN_A_PAST_VISIT = ("New Presentation Contextually Grounded in a Past EMR "
                                  "Visit/Admission (e.g. 'it's back like last time')")
AS_THE_SEGMENT_IS_GROUNDED: Tuple[Tuple[str, str, str, int], ...] = (
    # Silicosis presented as new, with two earlier clinic visits for it on the record.
    ("PT000104", "S-008", "SEG-01", 7),
)

# Record number, session, segment, the topic as written, and the topic the cited visit supports.
AS_THE_SEGMENT_IS_ABOUT: Tuple[Tuple[str, str, str, str, str], ...] = (
    # A life-threatening head injury in a record whose only critical admission is a cholera
    # dehydration, and which holds no head injury anywhere.
    ("EV000095", "S-002", "SEG-01", "Severe Traumatic Brain Injury",
     "Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)"),
    # A strain named for work, on a woman of sixty-nine retired from trading, whose own note puts
    # the lifting in her son's household. The corpus already treats the two names as analogues.
    # A walkthrough of a varicella pneumonia admission, filed under the advanced cancer that made
    # her susceptible to it. Every word of the brief, including the quote it opens with, is about
    # the admission; only the topic field says otherwise.
    ("PT001243", "S-001", "SEG-01", "Advanced cancer, palliative phase", "Chickenpox"),
    ("PT000086", "S-013", "SEG-01", "Occupational muscle strain", "Musculoskeletal Strain"),
    ("PT000126", "S-019", "SEG-02", "Occupational muscle strain", "Musculoskeletal Strain"),
    ("PT000211", "S-013", "SEG-04", "Occupational muscle strain", "Musculoskeletal Strain"),
    # A hand dermatitis filed as occupational on a bank manager who has not worked for years, whose
    # own note now has it flaring with the household cleaning.
    ("PT001453", "S-001", "SEG-01", "Occupational contact dermatitis (from oils/solvents)",
     "Contact Dermatitis"),
)


# A conversation about a condition the patient carries, citing a visit about something else. The
# citation is what makes the brief describe the visit's complaint as a symptom of the condition, so
# it goes and the brief is written again from the condition alone.
AS_THE_SEGMENT_STANDS_ON_A_CONDITION: Tuple[Tuple[str, str, str], ...] = (
    # A palliative care plan citing the varicella pneumonia admission beside it, which left the
    # plan describing a chickenpox rash as what her advanced cancer leads with.
    ("PT001243", "S-001", "SEG-02"),
)


def _the_segment(seeds: Dict[str, Any], mrn: str, session_id: str,
                 segment_id: str) -> Tuple[Any, Any]:
    """One session and one of its segments, or a pair of `None` where the record has neither.

    Args:
        seeds: The cohort's conversations.
        mrn: The record number.
        session_id: The session to find.
        segment_id: The segment within it.

    Returns:
        The session and the segment.
    """
    sessions = {str(one.get("session_id")): one
                for one in (seeds.get(mrn) or {}).get("sessions") or ()}
    session = sessions.get(session_id)
    if session is None:
        return None, None
    found = next((one for one in session.get("segments") or ()
                  if str(one.get("segment_id")) == segment_id), None)
    return session, found


def _the_brief_rebuilt(segment: Dict[str, Any], patient: Dict[str, Any],
                       session: Dict[str, Any], seeds: Dict[str, Any]) -> None:
    """Write one segment's brief again from the segment as it now stands."""
    sessions = {str(one.get("session_id")): one
                for one in (seeds.get(patient["mrn_no"]) or {}).get("sessions") or ()}
    timeline = {entry.get("event_index"): entry
                for entry in patient.get("expected_event_timeline") or ()}
    segment["details"] = build_segment_details(segment, patient, session, timeline, sessions)


def the_briefs_of_the_sitting_rebuilt(session: Dict[str, Any], patient: Dict[str, Any],
                                      seeds: Dict[str, Any]) -> int:
    """Write every brief in one sitting again, in place.

    A brief names the topics of the segments beside it -- "this session also covers SEG-01
    (Hepatitis C)" -- so renaming one segment leaves its neighbours describing the topic it used to
    have. The whole sitting is written again for it, which is also how a brief that was already
    right stays unchanged.

    Args:
        session: The sitting, whose briefs are corrected in place.
        patient: The patient the briefs describe.
        seeds: The cohort's conversations, for the sittings a brief looks back to.

    Returns:
        How many briefs changed.
    """
    changed = 0
    for segment in session.get("segments") or ():
        written = segment.get("details")
        _the_brief_rebuilt(segment, patient, session, seeds)
        if segment.get("details") != written:
            changed += 1
    return changed


def the_topics_settled(seeds: Dict[str, Any], patients: Dict[str, Dict[str, Any]]) -> int:
    """Rename every hand-read topic in one cohort, in place.

    The brief the segment carries quotes its topic, so it is rebuilt from the renamed segment. A
    stand-in speaker goes with it: the proxy was there because the old topic left the patient unable
    to speak, and the corpus has every other conversation about this one reported by the patient.

    Args:
        seeds: The cohort's conversations, corrected in place.
        patients: The cohort's biodata, by record number.

    Returns:
        How many segments changed.
    """
    changed = 0
    for mrn, session_id, segment_id, was, instead in AS_THE_SEGMENT_IS_ABOUT:
        if mrn not in patients:
            continue
        session, segment = _the_segment(seeds, mrn, session_id, segment_id)
        if segment is None:
            continue
        if segment.get("specific_condition_name") == was:
            segment["specific_condition_name"] = instead
            segment.pop("speaker", None)
            changed += 1
        if segment.get("specific_condition_name") == instead:
            changed += the_briefs_of_the_sitting_rebuilt(session, patients[mrn], seeds)
    return changed


def the_plans_standing_on_a_condition(seeds: Dict[str, Any],
                                     patients: Dict[str, Dict[str, Any]]) -> int:
    """Take the citation away from every hand-read plan about a condition, in place.

    The brief is written again afterwards, because it is the citation that put the cited visit's
    complaint into the plan's account of the condition.

    Args:
        seeds: The cohort's conversations, corrected in place.
        patients: The cohort's biodata, by record number.

    Returns:
        How many segments changed.
    """
    changed = 0
    for mrn, session_id, segment_id in AS_THE_SEGMENT_STANDS_ON_A_CONDITION:
        if mrn not in patients:
            continue
        session, segment = _the_segment(seeds, mrn, session_id, segment_id)
        if segment is None or not segment.get("linked_emr_event_indices"):
            continue
        segment["linked_emr_event_indices"] = []
        _the_brief_rebuilt(segment, patients[mrn], session, seeds)
        changed += 1
    return changed


def the_presentations_grounded(seeds: Dict[str, Any],
                               patients: Dict[str, Dict[str, Any]]) -> int:
    """Read a presentation the record already holds as the grounded one it is, in place.

    Args:
        seeds: The cohort's conversations, corrected in place.
        patients: The cohort's biodata, by record number.

    Returns:
        How many segments changed.
    """
    changed = 0
    for mrn, session_id, segment_id, event in AS_THE_SEGMENT_IS_GROUNDED:
        if mrn not in patients:
            continue
        session, segment = _the_segment(seeds, mrn, session_id, segment_id)
        if segment is None:
            continue
        cited = sorted(set(segment.get("linked_emr_event_indices") or ()) | {event})
        if (segment.get("discussion_type") == IT_IS_GROUNDED_IN_A_PAST_VISIT
                and segment.get("linked_emr_event_indices") == cited):
            continue
        segment["discussion_type"] = IT_IS_GROUNDED_IN_A_PAST_VISIT
        segment["linked_emr_event_indices"] = cited
        _the_brief_rebuilt(segment, patients[mrn], session, seeds)
        changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's topics."""
    patients_file, seeds_file = COHORT_FILES[cohort]
    path = DATA_DIR / seeds_file
    seeds = json.loads(path.read_text(encoding="utf-8"))
    patients = {patient["mrn_no"]: patient for patient in
                json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))}
    counted = {"a topic brought to what the cited visit is about":
               the_topics_settled(seeds, patients),
               "a presentation read against the visit that already records it":
               the_presentations_grounded(seeds, patients),
               "a plan standing on the condition rather than a visit about something else":
               the_plans_standing_on_a_condition(seeds, patients)}
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(path, seeds)
    return counted


def main() -> None:
    """Let the segment discuss what the record holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
