"""Let a blood pressure hold a pulse pressure a cuff can read.

A cuff reports a systolic and a diastolic, and the gap between them is the pulse pressure. Across
33,987 readings this corpus keeps that gap wide: the median is 42 mmHg, the fifth percentile 34 and
the first percentile 27. Fourteen records hold a reading under 20, and nine of those sit between 15
and 19 -- a narrow pulse pressure is what shock looks like, so 76/59 in a septic man and 64/48 in a
collapsed one stay as they are.

Fifteen readings across five records do not. EV000123's cholera presentation arrives at 71/70, a
pulse pressure of one; EV000103's road traffic injury at 77/74 and EV000193's envenomation at
64/61, both three. Those are not readings a cuff produces, and each sits at the head of a series
that then recovers through plausible values, so the systolic is what the record means and the
diastolic is what is wrong. The note says so too: EV000193's arrival is written up as "profound
hypotension (BP 64/61 mmHg)", which is a claim about the systolic.

Each of the fifteen takes the pulse pressure of the next reading in its own series that is already
plausible -- EV000123's 71/70 becomes 71/54, carrying the 17 mmHg of the 85/68 that follows it
fifteen minutes later; EV000193's first four readings take the 20 mmHg its 100/80 holds, which also
leaves its diastolics climbing 44, 50, 60, 70, 80 as the patient is resuscitated.

A reading is quoted wherever it is observed, so each is written in the visit's own vitals block, in
every observation chart row that holds it, in the daily notes and observations that recite it, and
in the four plan summaries that quote the arrival pressure.

Usage:
    python src/sampling/let_a_blood_pressure_hold_a_pulse_pressure_a_cuff_can_read.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
A_READING = re.compile(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$")
# The narrowest pulse pressure this corpus holds without the reading being a fault, which is the
# band its own shock presentations occupy.
THE_NARROWEST_A_CUFF_REPORTS = 15


class AsThePressureIsWidened(NamedTuple):
    """One blood pressure whose two halves are too close together to be a reading."""

    mrn: str
    at: int
    was: str
    instead: str
    times: int
    planned: int


AS_THE_PRESSURE_IS_WIDENED: Dict[str, Tuple[AsThePressureIsWidened, ...]] = {
    "train": (),
    "eval": (
        AsThePressureIsWidened("EV000080", 4, "49/38", "49/34", 4, 1),
        AsThePressureIsWidened("EV000103", 8, "77/74", "77/59", 3, 1),
        AsThePressureIsWidened("EV000103", 8, "85/78", "85/67", 1, 0),
        AsThePressureIsWidened("EV000103", 8, "90/80", "90/72", 1, 0),
        AsThePressureIsWidened("EV000123", 4, "71/70", "71/54", 4, 1),
        AsThePressureIsWidened("EV000131", 8, "80/69", "80/55", 4, 1),
        AsThePressureIsWidened("EV000193", 8, "64/61", "64/44", 4, 0),
        AsThePressureIsWidened("EV000193", 8, "70/68", "70/50", 2, 0),
        AsThePressureIsWidened("EV000193", 8, "80/72", "80/60", 2, 0),
        AsThePressureIsWidened("EV000193", 8, "90/78", "90/70", 2, 0),
    ),
}


def the_pulse_pressure_of(written: Any) -> Optional[int]:
    """The gap between one reading's two halves, or `None` where it is not a reading."""
    found = A_READING.match(str(written if written is not None else ""))
    return int(found.group(1)) - int(found.group(2)) if found else None


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_plan_item_at(record: Dict[str, Any], at: int) -> Optional[Dict[str, Any]]:
    """One item of a patient's planned timeline, found by the event index it numbers itself with."""
    return next((item for item in record.get("expected_event_timeline") or []
                 if item.get("event_index") == at), None)


def the_vitals_of(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Every vitals block of one visit, its own and each of its observation chart rows."""
    return ([event.get("vitals") or {}]
            + [row.get("vitals") or {} for row in event.get("observation_chart") or []])


def widened(event: Dict[str, Any], row: AsThePressureIsWidened) -> int:
    """Write one reading's diastolic wherever the visit observes it, in place.

    Args:
        event: The visit whose vitals, chart rows and note are rewritten in place.
        row: The two readings of the pressure and how many places hold it.

    Returns:
        How many places were written, which is nought once they all read the new pressure.

    Raises:
        ValueError: If the visit does not hold the old reading in as many places as measured.
    """
    anchored = re.compile(rf"(?<!\d){re.escape(row.was)}(?!\d)")
    held = sum(1 for vitals in the_vitals_of(event) if vitals.get("BP") == row.was)
    note = (event.get("note") or {}).get("note") or {}
    held += sum(len(anchored.findall(str(written))) for written in note.values())
    if not held:
        return 0
    if held != row.times:
        msg = (f"{row.mrn} visit {row.at} holds {row.was!r} in {held} places, "
               f"not {row.times}")
        raise ValueError(msg)
    for vitals in the_vitals_of(event):
        if vitals.get("BP") == row.was:
            vitals["BP"] = row.instead
    for field, written in note.items():
        if isinstance(written, str):
            note[field] = anchored.sub(row.instead, written)
    return held


def the_plan_followed(item: Dict[str, Any], row: AsThePressureIsWidened) -> int:
    """Write one plan item's quotation of a reading to the new pressure, in place.

    Args:
        item: The plan item whose summary is rewritten in place.
        row: The two readings of the pressure and how many places quote it.

    Returns:
        How many places were written, which is nought once they read the new pressure.

    Raises:
        ValueError: If the summary does not quote the old reading as many times as measured.
    """
    anchored = re.compile(rf"(?<!\d){re.escape(row.was)}(?!\d)")
    written = str(item.get("encounter_summary") or "")
    quoted = len(anchored.findall(written))
    if not quoted:
        return 0
    if quoted != row.planned:
        msg = (f"{row.mrn} visit {row.at} summary quotes {row.was!r} {quoted} times, "
               f"not {row.planned}")
        raise ValueError(msg)
    item["encounter_summary"] = anchored.sub(row.instead, written)
    return quoted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's blood pressures hold pulse pressures a cuff can read.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    chart_path = DATA_DIR / CHART_FILES[cohort]
    record_path = DATA_DIR / RECORD_FILES[cohort]
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    records = json.loads(record_path.read_text(encoding="utf-8"))
    by_record = {record["mrn_no"]: record for record in records}
    observed = quoted = 0
    for row in AS_THE_PRESSURE_IS_WIDENED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        observed += widened(event, row)
        item = the_plan_item_at(by_record.get(row.mrn) or {}, row.at)
        if item is not None:
            quoted += the_plan_followed(item, row)
    if observed and not dry_run:
        write(chart_path, chart)
    if quoted and not dry_run:
        write(record_path, records)
    counted = {"a pulse pressure no cuff reports": observed,
               "a plan summary quoting one": quoted}
    return {because: count for because, count in counted.items() if count}


def main() -> None:
    """Let every blood pressure hold a pulse pressure a cuff can read."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
