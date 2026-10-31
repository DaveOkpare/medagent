"""Let a planned visit be dated after the one before it.

`EncounterPlanItem.planned_date_offset` is supposed to run from oldest to most recent across a
patient's timeline, and `audit_emr_content` checks it. Three records break it. Two do so the same
way and both by two days: PT000220's visit 24 is dated "-8 weeks" where its visit 23 reads "-54 days", and
PT000310's visit 13 does the same against its visit 12.

Fifty-six days and fifty-four days are the same fortnight written two ways, so this is the coarse
vocabulary colliding rather than a visit told out of order -- which is why the fix is the date and
not the numbering. `renumber_visits_by_date` is the pass that moves a number instead, and running
it against today's corpus would renumber 3,219 visits across 320 patients to settle these two,
taking every chat segment's join key with it.

The date that moves is the coarse one, forward to the next step the record leaves free:

* PT000220's visit 24 is an outpatient prosthetic review. Visit 23 is a five-day admission from
  day 54, so the ward is occupied to day 50 and the next visit is a month later; the review takes
  "-7 weeks".
* PT000310's visit 13 is an emergency presentation and visit 14 an outpatient review, and visit 12
  is a five-day admission from day 54. That leaves days 49 to 43 free between the ward and visit
  15's own admission, so the presentation takes "-7 weeks" and the review moves off it to
  "-45 days". Its summary says "6 months after" and its subjective "7 days ago", neither of which
  a four-day move disturbs.

The third is not a vocabulary collision but an effect dated before its cause, so it moves the
other way about. PT000440's visit 4 is the chronic osteomyelitis of the tibia that
`let_the_record_say_what_took_the_limb` names as what took her limb; visit 5 is the prosthetic
review that follows the amputation, and it is dated four days earlier. Here the fine date is the
one that moves, and backwards: visit 3 sits at 426 days and visit 5 at 335, so visit 4 takes
"-13 months" and the sinus discharging "for 6 weeks" leads into an amputation two months later.
Her visits 8 and 9 are three days out of step the same way, which no check of this corpus reads
and which carries no causal claim, so they are left.

Both the plan's offset and the record's own are written, because the audit reads the plan as
authoritative and auto-fixes the record from it.

Usage:
    python src/sampling/let_a_planned_visit_be_dated_after_the_one_before_it.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago as days_ago

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
WHERE_THE_PLAN_DATES_IT = "planned_date_offset"
WHERE_THE_RECORD_DATES_IT = "date_offset"


class AsTheVisitIsDated(NamedTuple):
    """One planned visit dated further back than the visit before it."""

    mrn: str
    at: int
    was: str
    instead: str


AS_THE_VISIT_IS_DATED: Dict[str, Tuple[AsTheVisitIsDated, ...]] = {
    "train": (
        AsTheVisitIsDated("PT000220", 24, "-8 weeks", "-7 weeks"),
        AsTheVisitIsDated("PT000310", 14, "-7 weeks", "-45 days"),
        AsTheVisitIsDated("PT000310", 13, "-8 weeks", "-7 weeks"),
    ),
    "eval": (),
}
# The rows above move a coarse date forward a few days off an exact one it collided with. This one
# moves an exact date backwards two months, because what is wrong is not the vocabulary but the
# order: the cause is dated after its effect, and the room to put it right is behind.
AS_A_CAUSE_IS_DATED_BEFORE_ITS_EFFECT: Dict[str, Tuple[AsTheVisitIsDated, ...]] = {
    "train": (
        AsTheVisitIsDated("PT000440", 4, "-331 days", "-13 months"),
    ),
    "eval": (),
}
# A clinic visit dated inside one of its own record's ward stays would put the patient in two
# places, and nothing in this corpus does. PT000291 looked like it: her visit 9 is an outpatient
# impetigo review at 91 days and her visit 10 a five-day admission "-3 months" later. But three
# coarse months is 90 days here, not 91, so the review is the day before the admission rather than
# inside it, which is where a review belongs. The roster stays empty until a record earns a row.
AS_A_CLINIC_VISIT_IS_MOVED_OFF_A_WARD_STAY: Dict[str, Tuple[AsTheVisitIsDated, ...]] = {
    "train": (),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def it_runs_backwards(record: Dict[str, Any]) -> Tuple[Tuple[int, int], ...]:
    """Every pair of planned visits whose dates run against their own numbering.

    Args:
        record: One patient record.

    Returns:
        The index pairs where the later-numbered visit is dated further in the past.
    """
    dated = [(item["event_index"], days_ago(item.get(WHERE_THE_PLAN_DATES_IT)))
             for item in record.get("expected_event_timeline") or []]
    readable = [(at, when) for at, when in dated if when is not None]
    return tuple((earlier, later) for (earlier, before), (later, after)
                 in zip(readable, readable[1:]) if after > before)


def dated(event: Dict[str, Any], item: Dict[str, Any], row: AsTheVisitIsDated) -> bool:
    """Write one visit's date in the plan and in the record, in place.

    Args:
        event: The visit whose metadata is rewritten in place.
        item: The plan item whose offset is rewritten in place.
        row: The two readings of the date.

    Returns:
        Whether the date was written, which is `False` once both already read the new one.

    Raises:
        ValueError: If either reads neither date.
    """
    planned = item.get(WHERE_THE_PLAN_DATES_IT)
    recorded = (event.get("metadata") or {}).get(WHERE_THE_RECORD_DATES_IT)
    if planned == row.instead and recorded == row.instead:
        return False
    if row.was not in (planned, recorded):
        msg = (f"{row.mrn} visit {row.at} is dated {planned!r} in the plan and {recorded!r} in "
               f"the record, neither of them {row.was!r}")
        raise ValueError(msg)
    item[WHERE_THE_PLAN_DATES_IT] = row.instead
    event["metadata"][WHERE_THE_RECORD_DATES_IT] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's planned visits each be dated after the visit before it.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}
    written = 0
    for row in (AS_THE_VISIT_IS_DATED[cohort] + AS_A_CAUSE_IS_DATED_BEFORE_ITS_EFFECT[cohort]
                + AS_A_CLINIC_VISIT_IS_MOVED_OFF_A_WARD_STAY[cohort]):
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if event is None or item is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += dated(event, item, row)
    if written and not dry_run:
        write(chart_path, chart)
        write(record_path, records)
    return {"a visit dated further back than the one before it": written} if written else {}


def main() -> None:
    """Let every planned visit be dated after the one before it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
