"""Date every visit after the one numbered before it.

A record numbers its visits in the order they happened, and dates each one by how long ago it was.
Two records disagree with themselves. PT000220's twenty-third visit is dated "-54 days" between a
twenty-second at "-2 months" and a twenty-fourth at "-8 weeks", which is sixty days ago and
fifty-six: the twenty-third is dated four days after the visit numbered after it. PT000310's
twelfth does the same between "-2 months" and "-8 weeks".

Both are the same accident. Every visit around them is dated in the coarse vocabulary the corpus
plans in -- four months, two months, eight weeks, seven weeks -- and the one out of order is the
one dated to the day, by a pass that wanted two visits off one date and counted from the wrong
neighbour. Fifty-four days ago is between seven and eight weeks, so it reads as a visit that
happened after the one numbered next.

The date moves, not the number. The numbering is what the whole record is threaded on: the plan's
timeline entry, the chat segments' `linked_emr_event_indices` and every past-visit citation name a
visit by its index, while the offset is named by nothing. So each is dated fifty-eight days ago,
which is inside the gap its neighbours leave it -- after sixty, before fifty-six -- and
`the_plan_beside_each_visit` carries the plan's copy with it.

Usage:
    python src/sampling/let_a_record_run_in_the_order_it_is_numbered.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.the_plan_beside_each_visit import kept_in_step, the_planned_event

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class AsTheVisitIsDated(NamedTuple):
    """One visit dated out of the order its record numbers it in."""

    mrn: str
    at: int
    was: str
    instead: str
    because: str


AS_THE_VISIT_IS_DATED: Dict[str, Tuple[AsTheVisitIsDated, ...]] = {
    "train": (
        AsTheVisitIsDated("PT000220", 23, "-54 days", "-58 days",
                          "between a visit sixty days back and one fifty-six days back"),
        AsTheVisitIsDated("PT000310", 12, "-54 days", "-58 days",
                          "between a visit sixty days back and one fifty-six days back"),
    ),
    "eval": (),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_visits_dated_out_of_order(events: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    """Every pair of a record's visits whose dates run against their numbering.

    Args:
        events: One record's whole chart.

    Returns:
        The indices of each earlier-numbered visit and the later-numbered one dated before it.
    """
    dated = []
    for event in events:
        metadata = event.get("metadata") or {}
        days_ago = parse_date_offset_days_ago(metadata.get("date_offset") or "")
        if days_ago is not None:
            dated.append((metadata.get("event_index"), days_ago))
    dated.sort()
    return [(first, second) for (first, back), (second, later) in zip(dated, dated[1:])
            if later > back]


def dated(event: Dict[str, Any], patient: Dict[str, Any], row: AsTheVisitIsDated) -> bool:
    """Date one visit inside the gap its neighbours leave it, in place.

    Args:
        event: The visit, whose metadata is rewritten in place.
        patient: The record, whose plan is brought in step.
        row: The visit and the two offsets.

    Returns:
        Whether the date was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the visit records neither offset.
    """
    metadata = event.get("metadata") or {}
    written = str(metadata.get("date_offset") or "")
    if written == row.instead:
        return False
    if written != row.was:
        msg = f"{row.mrn} visit {row.at} is dated {written!r}, not {row.was!r}"
        raise ValueError(msg)
    metadata["date_offset"] = row.instead
    kept_in_step(the_planned_event(patient.get("expected_event_timeline"), row.at), metadata)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Date one cohort's out-of-order visits, counting the gap each was moved into."""
    seeds_file, chart_file = COHORT_FILES[cohort]
    seeds = json.loads((DATA_DIR / seeds_file).read_text(encoding="utf-8"))
    chart = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    by_record = {patient["mrn_no"]: patient for patient in seeds}
    counts: Dict[str, int] = {}
    for row in AS_THE_VISIT_IS_DATED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        patient = by_record.get(row.mrn)
        if event is None or patient is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        if dated(event, patient, row):
            counts[row.because] = counts.get(row.because, 0) + 1
    if not dry_run:
        write(DATA_DIR / chart_file, chart)
        write(DATA_DIR / seeds_file, seeds)
    return counts


def main() -> None:
    """Date every visit after the one numbered before it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
