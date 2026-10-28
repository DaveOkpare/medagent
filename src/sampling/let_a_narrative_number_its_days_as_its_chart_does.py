"""Let a hospital course narrative number its days as its own chart does.

Eight hundred and eighty-nine discharge narratives walk through a stay day by day, and ten of them
start counting at nought while the observation chart beside them starts at one. The two labels then
describe the same day: in every one of the ten, the figures under "Day 0" are the chart's day 1
06:00 row exactly -- PT000311's BP 119/76, HR 85 and 38.9 °C, PT000475's 118/76, 55 and 36.8,
EV000196's 39.0 and 125 -- and the section that follows under "Day 1" is the same day's later
rounds. PT000342's "Day 1: Vitals remained stable (BP 118-122/72-78, PR 76-80, Temp 36.8-37.2)" is
its chart's 12:00, 18:00 and 22:00 readings to the decimal.

PT001411 shows the whole shape at once. Its "Day 0" is the arrival that the chart logs at day 1
06:00, its "Day 1" is the olanzapine the chart logs at day 1 18:00, its "Day 2" matches the day 2
rows that record two hours of sleep and forty per cent of meals, and its "Day 7 (discharge)" is the
chart's last day. So nothing is shifted: a reader asking what happened on day three gets the right
rows. Only the admission is labelled twice.

Each narrative therefore takes one edit, the admission heading renumbered to the day its own chart
puts it on, and every later heading is left alone because every later heading already agrees.

Two look like the same fault and are not. PT001375 "completed 5 days of inpatient care and was
discharged in a stable condition on Day 6", which is the discharge morning after a five-day stay,
and EV000065 names a "Day 7 (outpatient continuation not required)" that is a plan for after
discharge rather than a day of the stay.

Usage:
    python src/sampling/let_a_narrative_number_its_days_as_its_chart_does.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
WHERE_THE_NARRATIVE_IS = "hospital_course_narrative"
A_NARROW_SPACE = " "
A_NO_BREAK_SPACE = " "
AN_EN_DASH = "–"


class AsTheDayIsNumbered(NamedTuple):
    """One narrative whose admission heading is numbered a day before its own chart."""

    mrn: str
    at: int
    was: str
    instead: str


AS_THE_DAY_IS_NUMBERED: Dict[str, Tuple[AsTheDayIsNumbered, ...]] = {
    "train": (
        AsTheDayIsNumbered("PT000179", 10, "Day 0 (06:00):", "Day 1 (admission, 06:00):"),
        AsTheDayIsNumbered("PT000286", 10,
                           f"Day{A_NARROW_SPACE}0 (06:00):",
                           f"Day{A_NARROW_SPACE}1 (admission, 06:00):"),
        AsTheDayIsNumbered("PT000311", 4,
                           f"Day 0 (06:00) {AN_EN_DASH} Admission:",
                           f"Day 1 (06:00) {AN_EN_DASH} Admission:"),
        AsTheDayIsNumbered("PT000342", 19,
                           f"(Day{A_NO_BREAK_SPACE}0).", f"(Day{A_NO_BREAK_SPACE}1)."),
        AsTheDayIsNumbered("PT000408", 13,
                           f"Day 0 (06:00) {AN_EN_DASH}",
                           f"Day 1 (admission, 06:00) {AN_EN_DASH}"),
        AsTheDayIsNumbered("PT000475", 27,
                           f"Day 0 (06:00) {AN_EN_DASH}",
                           f"Day 1 (admission, 06:00) {AN_EN_DASH}"),
        AsTheDayIsNumbered("PT001410", 2,
                           f"Day{A_NARROW_SPACE}0 (06:00):",
                           f"Day{A_NARROW_SPACE}1 (admission, 06:00):"),
        AsTheDayIsNumbered("PT001411", 1, "Day 0:", "Day 1 (admission):"),
    ),
    "eval": (
        AsTheDayIsNumbered("EV000128", 5,
                           f"Day{A_NARROW_SPACE}0 (admission, 06:00):",
                           f"Day{A_NARROW_SPACE}1 (admission, 06:00):"),
        AsTheDayIsNumbered("EV000196", 5, "Day 0 (admission):", "Day 1 (admission):"),
    ),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def numbered(event: Dict[str, Any], row: AsTheDayIsNumbered) -> bool:
    """Renumber one narrative's admission heading to the day its chart puts it on, in place.

    Args:
        event: The visit whose narrative is rewritten in place.
        row: The two readings of the heading.

    Returns:
        Whether the heading was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the narrative carries neither reading, or carries the old one twice.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(WHERE_THE_NARRATIVE_IS) or ""
    if row.instead in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[WHERE_THE_NARRATIVE_IS] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Renumber one cohort's admission headings.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    renumbered = 0
    for row in AS_THE_DAY_IS_NUMBERED[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        renumbered += numbered(event, row)
    if renumbered and not dry_run:
        write(path, chart)
    return {"an admission numbered a day before its own chart": renumbered} if renumbered else {}


def main() -> None:
    """Let every narrative number its days as the chart beside it does."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
