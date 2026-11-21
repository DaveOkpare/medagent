"""
Grades a conversation about a past visit as badly as that visit was.

The corpus holds, deliberately, that a conversation about a past visit carries the severity of that
visit: `let_the_convalescent_chat_hold_no_crisis` says so in as many words when it declines to
touch severity, and `let_a_walkthrough_be_graded_by_the_visit_it_explains` enforces it one patient
at a time. `integrity_rules` checks it, and two hundred and ninety-eight walkthroughs and detail
retrievals fail. The reading splits them three ways.

Fifty-four are the documented multi-link pattern: a segment citing two visits is graded by one of
them, and fifty-one of these carry the grading of the worse visit they cite rather than of the
first. That is how the corpus writes a conversation about an admission and the clinic review
beside it, and they are left alone.

Two hundred and thirty-eight are graded as something other than any visit they cite. Two hundred
and twenty-seven cite one visit only and sit below it -- a hundred and nine moderate against a
severe admission, eighty moderate against a life-threatening one -- and eleven cite several and
match none. Sixteen more are misgraded the same way and the rule never says so, because their
condition is not in the schema and `clinical_issues` reports that and stops before it reads the
severity: what the grading answers to is the visit, not the condition, so they move too. Each of
the two hundred and fifty-four takes the grading of the visit it is about, which is the first one
it cites.

Thirty-one of them also state that grading in words, in the clause `add_segment_details` derives
from the field, and the house helper that owns that clause rewrites it; in every one of them the
standing clause is the house gloss verbatim, so nothing is being guessed at, and a brief holding
any other severity wording is refused rather than edited. The remaining two hundred and twenty-three
say nothing about how bad it was, and two use a severity word for a finding rather than a grade --
a mild expressive dysphasia, a mild allergic contact dermatitis -- which is why the clause is
rewritten by name and the prose around it is not touched.

Six are left, and in every one of them the fault is the condition rather than the grading: the
segment names a milder illness than the visit recorded. Three call an inpatient chronic leg ulcer a
chronic non-healing wound, one calls an intensive-care asthma exacerbation a chronic asthma review,
one calls an intensive-care severe malaria an uncomplicated one, and one is a pneumonia against an
emergency attendance the record grades life-threatening and gives no condition for. Giving those
six their visit's grading would put the segment outside the severity range its own condition
allows, and renaming a segment's condition drags its category, its brief, its session's themes and
its recap with it. They are named in `AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT` with the reading, for a
pass that does that properly.

Usage:
    python src/sampling/let_a_look_back_be_graded_by_the_visit_it_is_about.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write
from sampling.add_segment_details import _SEVERITY_LAY
from sampling.integrity_rules import RETRIEVAL_TYPES
from sampling.let_the_brief_say_what_the_segment_holds import the_severity_reading

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
# What was measured, as the docstring sets it out. A re-run finds nothing.
# Four more look-backs (PT000013 S-013, PT000316 S-003, PT000475 S-015, PT000490 S-013) are graded by the later visit
# they cite since `let_a_segment_cite_its_visits_oldest_first` put the older visit first: their Stable severity is
# the follow-up's, cited beside the earlier admission, which is the design this class already holds.
LOOK_BACKS_THE_RULE_REPORTS = 302
GRADED_BY_ANOTHER_VISIT_THEY_CITE = 58
REGRADED = 254
OF_THOSE_THE_RULE_REPORTS = 238
WHOSE_CONDITION_THE_SCHEMA_DOES_NOT_HOLD = 16
BRIEFS_WHOSE_CLAUSE_FOLLOWED = 31
LEFT_BECAUSE_THE_SEGMENT_UNDER_NAMES_ITS_VISIT = 6


class AsTheSegmentUnderNamesItsVisit(NamedTuple):
    """One look-back whose condition, not whose grading, is the half that is wrong."""

    mrn: str
    session_id: str
    segment_id: str
    condition: str
    stated: str
    recorded: str
    reason: str


AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT: Tuple[AsTheSegmentUnderNamesItsVisit, ...] = (
    AsTheSegmentUnderNamesItsVisit(
        "PT000824", "S-001", "SEG-01", "Chronic non-healing wound", "Moderate", "Severe",
        "an inpatient chronic leg ulcer, which is not a wound that merely will not heal"),
    AsTheSegmentUnderNamesItsVisit(
        "PT000824", "S-001", "SEG-02", "Chronic non-healing wound", "Moderate", "Severe",
        "the same admission, read by the second segment of the same conversation"),
    AsTheSegmentUnderNamesItsVisit(
        "PT001000", "S-001", "SEG-01", "Chronic non-healing wound", "Moderate", "Severe",
        "an inpatient chronic leg ulcer, which is not a wound that merely will not heal"),
    AsTheSegmentUnderNamesItsVisit(
        "PT001164", "S-001", "SEG-01", "Pneumonia", "Moderate", "Life Threatening",
        "an emergency attendance graded life-threatening that names no condition of its own"),
    AsTheSegmentUnderNamesItsVisit(
        "PT001283", "S-001", "SEG-02", "Asthma, chronic management and follow-up", "Moderate",
        "Life Threatening",
        "an intensive-care asthma exacerbation, which is not a chronic management review"),
    AsTheSegmentUnderNamesItsVisit(
        "PT001387", "S-001", "SEG-02", "Malaria, uncomplicated", "Moderate", "Life Threatening",
        "an intensive-care severe malaria with complications, which is not an uncomplicated one"),
)
WHERE_THE_CONDITION_IS_THE_WRONG_HALF: FrozenSet[Tuple[str, str, str]] = frozenset(
    (row.mrn, row.session_id, row.segment_id) for row in AS_THE_SEGMENT_UNDER_NAMES_ITS_VISIT)


def the_grading_of_the_visit_it_is_about(segment: Dict[str, Any],
                                         by_index: Dict[int, Dict[str, Any]]) -> Optional[str]:
    """How badly the visit a look-back is about was graded.

    The visit it is about is the one it cites first, which is the citation `integrity_rules` reads
    the severity off. A segment whose first citation the record does not hold is a dangling link
    rather than a misgrading, and is not this pass's to answer.

    Args:
        segment: The session segment.
        by_index: The patient's visits, by event number.

    Returns:
        The primary visit's severity, or `None` where there is no such visit.
    """
    links = segment.get("linked_emr_event_indices") or []
    visit = by_index.get(links[0]) if links else None
    return visit["metadata"]["severity"] if visit is not None else None


def the_gradings_cited_beside_it(segment: Dict[str, Any],
                                 by_index: Dict[int, Dict[str, Any]]) -> List[str]:
    """How badly each visit a look-back cites after the first was graded.

    Args:
        segment: The session segment.
        by_index: The patient's visits, by event number.

    Returns:
        One severity per later citation the record holds.
    """
    return [by_index[index]["metadata"]["severity"]
            for index in (segment.get("linked_emr_event_indices") or [])[1:]
            if index in by_index]


def needs_the_grading_of_its_visit(segment: Dict[str, Any],
                                   by_index: Dict[int, Dict[str, Any]]) -> bool:
    """Whether a look-back is graded as something other than any visit it cites.

    Args:
        segment: The session segment.
        by_index: The patient's visits, by event number.

    Returns:
        Whether the grading has to move. A segment carrying the grading of a later visit it cites
        is the corpus's own multi-link pattern and is left alone.
    """
    if segment.get("discussion_type") not in RETRIEVAL_TYPES:
        return False
    recorded = the_grading_of_the_visit_it_is_about(segment, by_index)
    if recorded is None or segment.get("severity") == recorded:
        return False
    return segment["severity"] not in the_gradings_cited_beside_it(segment, by_index)


def the_segment_graded(segment: Dict[str, Any], recorded: str) -> bool:
    """Give one look-back its visit's grading, and its brief the words for it, in place.

    Args:
        segment: The session segment, corrected in place.
        recorded: How badly the visit it is about was graded.

    Returns:
        Whether the brief's severity clause followed the field.

    Raises:
        ValueError: If the brief holds a severity clause that is not the house gloss for the
            grading the segment is being moved off, so the brief in front of the pass is not the
            one the field describes.
    """
    details = str(segment.get("details") or "")
    standing = _SEVERITY_LAY.get(str(segment.get("severity") or ""))
    held = [clause for clause in _SEVERITY_LAY.values() if clause in details]
    if held and held != [standing]:
        msg = f"Brief states a grading of its own: {held!r}"
        raise ValueError(msg)
    segment["severity"] = recorded
    segment["details"] = the_severity_reading(details, segment)
    return segment["details"] != details


def the_record_graded(mrn: str, encounters: Any, record: Dict[str, Any]) -> Dict[str, int]:
    """Grade every look-back in one record by the visit it is about, in place.

    Args:
        mrn: The patient's record number.
        encounters: Their visits.
        record: Their conversations, corrected in place.

    Returns:
        How many were regraded, how many briefs followed, and how many were left by hand.
    """
    by_index = {(one.get("metadata") or {}).get("event_index"): one for one in encounters or []}
    counted = {"regraded": 0, "briefs": 0, "by hand": 0}
    for session in record.get("sessions") or []:
        for segment in session.get("segments") or []:
            if not needs_the_grading_of_its_visit(segment, by_index):
                continue
            if (mrn, session.get("session_id"),
                    segment.get("segment_id")) in WHERE_THE_CONDITION_IS_THE_WRONG_HALF:
                counted["by hand"] += 1
                continue
            counted["briefs"] += the_segment_graded(
                segment, the_grading_of_the_visit_it_is_about(segment, by_index))
            counted["regraded"] += 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Grade one cohort's look-backs by the visits they are about."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = read(DATA_DIR / patients_file)
    encounters = read(DATA_DIR / emr_file)
    seeds = read(DATA_DIR / seed_file)
    counted = {"look-backs graded by the visit they are about": 0,
               "briefs whose severity clause followed the field": 0,
               "left by hand because the segment under-names its visit": 0}
    for patient in patients:
        mrn = patient["mrn_no"]
        moved = the_record_graded(mrn, encounters.get(mrn), seeds.get(mrn) or {})
        counted["look-backs graded by the visit they are about"] += moved["regraded"]
        counted["briefs whose severity clause followed the field"] += moved["briefs"]
        counted["left by hand because the segment under-names its visit"] += moved["by hand"]
    if not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return counted


def main() -> None:
    """Let every conversation about a past visit be graded as badly as that visit was."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
