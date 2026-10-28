"""Let every record spell its fields the way the rest of the corpus spells them.

Walking every list of objects in the corpus and counting the key sets each one comes in finds most
of the variation to be honest optionality -- a panel carries a `day` or it does not, a segment
carries an attachment or it does not, a note's keys are the five its own type requires. Four are
not optionality at all, and each one hides a record from anybody reading the field by name.

Five fluid balance rows in two records spell the intravenous intake `intraneous_intake_ml`. The
other 6,186 spell it `intravenous_intake_ml`, so a consumer summing intake over a stay silently
drops a day of PT000292's and PT001381's.

Four notes describe their author under `role` where 7,403 use `specialty`. All four say
"Optometrist", so the specialty is there -- it is only filed under a name nothing reads.

Forty-four metrics in one visit carry a `unit` beside the `observed_value` that already contains
it: `{"observed_value": "24.1 x10^9/L", "unit": "x10^9/L"}`. Every one of the 240,310 metrics in
the corpus writes its unit inside the value, and all forty-four of these do too, so the extra key
is duplication that only the one visit has.

Thirty-seven metrics in another visit time an hourly series with `time_hour`, an integer counting
hours from admission, where the thirty-nine metrics of the only other hourly series use `time` and
a clock. `normalize_serial_labs`'s own `REPORT_FIELDS` names `time` and not `time_hour`, so the
hours are rewritten as the clock they fall on, read from the chart's own first round: EV000427 was
admitted at 06:00 on day 1, so hour 0 is "06:00" and hour 34 is "16:00 (Day 2)". The space before
the day number is the narrow one PT000190 uses, because a second spelling of the same marker would
be the fault this pass exists to settle.

Usage:
    python src/sampling/let_every_record_spell_its_fields_one_way.py [--dry-run]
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
HOW_THE_INTAKE_IS_MISSPELLED = "intraneous_intake_ml"
HOW_THE_INTAKE_IS_SPELLED = "intravenous_intake_ml"
HOW_THE_AUTHOR_IS_MISFILED = "role"
HOW_THE_AUTHOR_IS_FILED = "specialty"
A_UNIT_THE_VALUE_ALREADY_CARRIES = "unit"
HOW_AN_HOUR_IS_WRITTEN = "time_hour"
HOW_A_TIME_IS_WRITTEN = "time"
HOURS_IN_A_DAY = 24
# The space PT000190's series puts between "Day" and its number, which is the only other hourly
# series in the corpus and therefore the spelling to match.
A_NARROW_SPACE = " "


class AtTheVisit(NamedTuple):
    """One visit a misspelling or a stray key was measured at."""

    mrn: str
    at: int


AS_THE_INTAKE_IS_SPELLED: Dict[str, Tuple[AtTheVisit, ...]] = {
    "train": (AtTheVisit("PT000292", 2), AtTheVisit("PT001381", 1)),
    "eval": (),
}
AS_THE_AUTHOR_IS_FILED: Dict[str, Tuple[AtTheVisit, ...]] = {
    "train": (AtTheVisit("PT000092", 16), AtTheVisit("PT000111", 10),
              AtTheVisit("PT000281", 5), AtTheVisit("PT000281", 7)),
    "eval": (),
}
AS_THE_UNIT_IS_DROPPED: Dict[str, Tuple[AtTheVisit, ...]] = {
    "train": (AtTheVisit("PT000224", 11),),
    "eval": (),
}
AS_THE_HOUR_BECOMES_A_CLOCK: Dict[str, Tuple[AtTheVisit, ...]] = {
    "train": (),
    "eval": (AtTheVisit("EV000427", 1),),
}


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def the_intake_spelled(event: Dict[str, Any]) -> int:
    """Spell every fluid balance row's intravenous intake the way the corpus does, in place.

    Args:
        event: The visit whose fluid balance is rewritten in place.

    Returns:
        How many rows were respelled.
    """
    respelled = 0
    for position, row in enumerate(event.get("fluid_balance") or []):
        if HOW_THE_INTAKE_IS_MISSPELLED not in row:
            continue
        event["fluid_balance"][position] = {
            (HOW_THE_INTAKE_IS_SPELLED if key == HOW_THE_INTAKE_IS_MISSPELLED else key): value
            for key, value in row.items()}
        respelled += 1
    return respelled


def the_author_filed(event: Dict[str, Any]) -> int:
    """File a note's author under the key the rest of the corpus files them under, in place.

    Args:
        event: The visit whose author role is rewritten in place.

    Returns:
        One where the key was renamed, nought where it already reads the right one.
    """
    author = (event.get("note") or {}).get("author_role") or {}
    if HOW_THE_AUTHOR_IS_MISFILED not in author:
        return 0
    event["note"]["author_role"] = {
        (HOW_THE_AUTHOR_IS_FILED if key == HOW_THE_AUTHOR_IS_MISFILED else key): value
        for key, value in author.items()}
    return 1


def the_units_dropped(event: Dict[str, Any]) -> int:
    """Drop the metric-level unit the observed value already carries, in place.

    Args:
        event: The visit whose panels are rewritten in place.

    Returns:
        How many metrics lost the duplicate key.

    Raises:
        ValueError: If a value does not already carry the unit beside it.
    """
    dropped = 0
    for panel in event.get("lab_results") or []:
        for metric in panel.get("metrics") or []:
            unit = metric.get(A_UNIT_THE_VALUE_ALREADY_CARRIES)
            if unit is None:
                continue
            if str(unit) not in str(metric.get("observed_value") or ""):
                msg = (f"{metric.get('name')!r} reads {metric.get('observed_value')!r}, "
                       f"which does not carry {unit!r}")
                raise ValueError(msg)
            del metric[A_UNIT_THE_VALUE_ALREADY_CARRIES]
            dropped += 1
    return dropped


def the_clock_at(event: Dict[str, Any], hour: int) -> str:
    """The clock an hour from admission falls on, written the way a serial panel writes it.

    Args:
        event: The visit, whose chart gives the hour the patient was admitted at.
        hour: Hours since admission.

    Returns:
        The clock time, with the day in brackets after the first.

    Raises:
        ValueError: If the chart has no first round to count from.
    """
    rounds = event.get("observation_chart") or []
    if not rounds:
        msg = "a chart with no rounds cannot say what hour the patient arrived at"
        raise ValueError(msg)
    arrived = int(str(rounds[0].get("clock_time") or "0:00").split(":")[0])
    day, clock = divmod(arrived + hour, HOURS_IN_A_DAY)
    written = f"{clock:02d}:00"
    return written if day == 0 else f"{written} (Day{A_NARROW_SPACE}{day + 1})"


def the_hours_written_as_clocks(event: Dict[str, Any]) -> int:
    """Write an hourly series' times the way the corpus's other serial panel writes them, in place.

    Args:
        event: The visit whose panels are rewritten in place.

    Returns:
        How many metrics were rewritten.
    """
    rewritten = 0
    for panel in event.get("lab_results") or []:
        for position, metric in enumerate(panel.get("metrics") or []):
            if HOW_AN_HOUR_IS_WRITTEN not in metric:
                continue
            clock = the_clock_at(event, int(metric[HOW_AN_HOUR_IS_WRITTEN]))
            panel["metrics"][position] = {
                (HOW_A_TIME_IS_WRITTEN if key == HOW_AN_HOUR_IS_WRITTEN else key):
                (clock if key == HOW_AN_HOUR_IS_WRITTEN else value)
                for key, value in metric.items()}
            rewritten += 1
    return rewritten


THE_SPELLINGS_SETTLED = (
    ("a fluid balance spelling its intravenous intake its own way", AS_THE_INTAKE_IS_SPELLED,
     the_intake_spelled),
    ("an author filed under a key nothing reads", AS_THE_AUTHOR_IS_FILED, the_author_filed),
    ("a metric repeating the unit its value carries", AS_THE_UNIT_IS_DROPPED, the_units_dropped),
    ("an hourly series timed in hours rather than clocks", AS_THE_HOUR_BECOMES_A_CLOCK,
     the_hours_written_as_clocks),
)


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's field spellings.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    for because, measured, settle in THE_SPELLINGS_SETTLED:
        for row in measured[cohort]:
            event = the_visit_at(chart.get(row.mrn) or [], row.at)
            if event is None:
                msg = f"No visit {row.at} of {row.mrn}"
                raise ValueError(msg)
            settled = settle(event)
            if settled:
                counts[because] = counts.get(because, 0) + settled
    if counts and not dry_run:
        write(path, chart)
    return counts


def main() -> None:
    """Let every record spell its fields the way the rest of the corpus spells them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
