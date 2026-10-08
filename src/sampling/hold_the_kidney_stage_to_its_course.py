"""
Stops a chronic kidney stage improving between one mention and the next.

The figures are already held: no record's filtration rate falls into failure and climbs back. The
labels are not. Sixteen records name the stage in passing -- in a list of background conditions, in
the sentence that sets the scene -- at visits that measure no filtration at all, and those mentions
wander. PT000209 reads stage 3 for eight visits, stage 5 at 630 days, then 3, 5, 3, 5, 3, 5, 5, 3, 5
across the two years that follow, each one a bare assertion with nothing behind it.

A stage is a floor. Scarring does not unscar, so once a record has reached a stage every later
mention is at that stage or worse. The one exception the record itself records is an acute injury on
top, which deepens the stage while it lasts and then passes, so an injured visit may name one stage
worse than the floor without becoming the floor. Where a visit measures the filtration, the rate is
what the stage is read off and `hold_the_kidney_label_to_its_rate` settles it; this pass leaves those
alone and holds only the mentions that assert a stage without measuring one.

Usage:
    python src/sampling/hold_the_kidney_stage_to_its_course.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.hold_the_failing_kidney_to_its_course import AN_INJURY_ON_TOP
from sampling.hold_the_kidney_label_to_its_rate import (
    A_STAGE_NAMED,
    stage_named_by,
    the_rate_at,
    the_stage_for,
    with_the_stage,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# How far a kidney has gone, in order. The halves of stage 3 share a rung, because a record that says
# stage 3 where it reached 3b has named the right stage loosely rather than the wrong stage.
HOW_FAR_IT_HAS_GONE = {"1": 0, "2": 1, "3": 2, "3a": 2, "3b": 2, "4": 3, "5": 4}
WHAT_EACH_RUNG_IS_CALLED = ("1", "2", "3", "4", "5")
# An injury on top deepens the stage while it lasts, so a visit that codes one may name a stage this
# much worse than the floor. More than that is not a dip, it is a different kidney.
AN_INJURY_DEEPENS_BY_AT_MOST = 1


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where a stage is asserted in passing."""
    return (encounter.get("note") or {}).get("note") or {}


def _diagnoses_of(encounter: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What one visit was coded for."""
    return (encounter.get("metadata") or {}).get("diagnoses") or []


def _everything_written(encounter: Dict[str, Any]) -> List[str]:
    """Every passage of one visit that can name a stage."""
    return ([str(item.get("name") or "") for item in _diagnoses_of(encounter)]
            + [written for written in _notes_of(encounter).values() if isinstance(written, str)])


def the_rungs_named(encounter: Dict[str, Any]) -> List[int]:
    """How far along one visit says the kidney is, wherever it says so."""
    return [HOW_FAR_IT_HAS_GONE[stage.lower()]
            for written in _everything_written(encounter)
            for found in A_STAGE_NAMED.finditer(written)
            if (stage := stage_named_by(found)).lower() in HOW_FAR_IT_HAS_GONE]


def _is_injured(encounter: Dict[str, Any]) -> bool:
    """Whether this visit codes an acute injury on top of the chronic disease."""
    return bool(AN_INJURY_ON_TOP.search(" | ".join(
        str(item.get("name") or "") for item in _diagnoses_of(encounter))))


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _oldest_first(encounters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The visits in the order they happened."""
    dated = [(days, encounter) for encounter in encounters if (days := _days_ago(encounter)) is not None]
    return [encounter for _, encounter in sorted(dated, key=lambda row: -row[0])]


def the_course_the_kidney_took(encounters: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """Every measurement of the kidney, oldest first.

    A measured filtration rate establishes the stage; a visit that only asserts one does not. The
    measurements made away from an acute injury are the ones that say what the chronic disease has
    reached, so those are the course where the record has any; where every measurement was taken
    during an injury, they are all there is to go on.

    Args:
        encounters: The patient's visits, oldest first.

    Returns:
        Each measuring visit's position in that order and the rung it puts the kidney on.
    """
    measured = [(position, encounter) for position, encounter in enumerate(encounters)
                if the_rate_at(encounter) is not None]
    settled = [row for row in measured if not _is_injured(row[1])]
    return [(position, HOW_FAR_IT_HAS_GONE[the_stage_for(the_rate_at(encounter)).lower()])
            for position, encounter in (settled or measured)]


def the_rung_nearest(position: int, course: List[Tuple[int, int]]) -> int:
    """The rung the measurement closest to one visit puts the kidney on.

    An asserted stage is the weakest thing a record can say about a kidney, so it follows the nearest
    thing that was actually measured rather than a running floor. A floor carried forward from an
    acute injury holds every later visit at the depth of a dip, and a floor that ignores the injuries
    altogether leaves a visit in the middle of years of failure asserting a working kidney.

    Args:
        position: Where the visit sits in the record, oldest first.
        course: What each measuring visit put the kidney on.

    Returns:
        The rung.
    """
    return min(course, key=lambda measured: (abs(measured[0] - position), measured[0]))[1]


def _held(encounter: Dict[str, Any], floor: int, ceiling: int) -> int:
    """Hold one visit's stage mentions between the floor and the ceiling, in place.

    Args:
        encounter: The visit.
        floor: The rung the record has already reached.
        ceiling: The deepest rung this visit may name.

    Returns:
        How many passages were restated.
    """
    def _instead(stage: str) -> Optional[str]:
        rung = HOW_FAR_IT_HAS_GONE.get(stage.lower())
        if rung is None or floor <= rung <= ceiling:
            return None
        return WHAT_EACH_RUNG_IS_CALLED[min(max(rung, floor), ceiling)]

    restated = 0
    for item in _diagnoses_of(encounter):
        name = str(item.get("name") or "")
        if (settled := with_the_stage(name, _instead)) != name:
            item["name"] = settled
            restated += 1
    for section, written in _notes_of(encounter).items():
        if isinstance(written, str) and (settled := with_the_stage(written, _instead)) != written:
            _notes_of(encounter)[section] = settled
            restated += 1
    return restated


def _asserted_stages_held(visits: List[Dict[str, Any]]) -> int:
    """Hold the stages a record asserts and never measures to their own order, in place.

    With nothing measured anywhere there is no course to read off, only the record's own word for it,
    so the rule is the weaker one: a stage may worsen but never improve.

    Args:
        visits: The patient's visits, oldest first.

    Returns:
        How many passages were restated.
    """
    reached, restated = None, 0
    for encounter in visits:
        named = the_rungs_named(encounter)
        if not named:
            continue
        if reached is None:
            reached = max(named)
            continue
        ceiling = (min(reached + AN_INJURY_DEEPENS_BY_AT_MOST, len(WHAT_EACH_RUNG_IS_CALLED) - 1)
                   if _is_injured(encounter) else max(reached, max(named)))
        restated += _held(encounter, reached, ceiling)
        if not _is_injured(encounter):
            reached = max(reached, max(named))
    return restated


def stages_held(encounters: List[Dict[str, Any]]) -> int:
    """Hold every asserted stage to the course the record's own measurements set, in place.

    Args:
        encounters: The patient's visits.

    Returns:
        How many passages were restated.
    """
    visits = _oldest_first(encounters)
    course = the_course_the_kidney_took(visits)
    if not course:
        return _asserted_stages_held(visits)
    restated = 0
    for position, encounter in enumerate(visits):
        if the_rate_at(encounter) is not None:
            continue
        floor = the_rung_nearest(position, course)
        ceiling = (min(floor + AN_INJURY_DEEPENS_BY_AT_MOST, len(WHAT_EACH_RUNG_IS_CALLED) - 1)
                   if _is_injured(encounter) else floor)
        restated += _held(encounter, floor, ceiling)
    return restated


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Hold one cohort's kidney stages to their course."""
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    passages = people = 0
    for encounters in emr.values():
        held = stages_held(encounters)
        passages += held
        people += bool(held)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"passages restated": passages, "patients": people}


def main() -> None:
    """Let every stated kidney stage follow the course the kidney has taken."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
