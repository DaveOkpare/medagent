"""
Lets the last two stays that name no day name one their own chart already holds.

`audit_emr_detail` reported thirty-one multi-day stays whose notes name no day. Reading the
matches apart gives three causes rather than one, and only the third is a note that says nothing.

The corpus names a day of the stay 1,670 times in digits and fourteen times in words -- "On day one
the patient arrived", "the fourth postoperative day" -- which a pattern of `\\bday\\s*\\d` cannot
see. Five hundred and eleven more sit immediately after a literal backslash-n where a newline
belongs, which glues the `n` to the `D` so that no word boundary can match: PT001343 walks "Day 2"
through "Day 5" in full and every one of them is invisible for that reason alone. Both are the note
naming its day, so `audit_emr_detail` now reads all three forms and reports neither.

The literal backslash-n is a fault of its own and not this one. One thousand seven hundred and
forty-three stood in the corpus across two hundred and thirteen records, which is why repairing two
of them here would have left two hundred and eleven reading the same way.
`let_a_note_break_its_lines_where_it_means_to` takes the whole class, so the tolerance the day
matcher gained for the escape is now a guard against its return rather than a reading of live data.

That leaves two notes that genuinely name no day of the stay they describe, and each takes a day
its own chart already numbers, quoting only figures the rounds of that day hold.

Usage:
    python src/sampling/let_a_stay_name_a_day_its_chart_holds.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# A day of the stay as the clause written here names one.
A_DAY_NAMED = re.compile(r"\bday\s*(\d{1,2})\b", re.I)

STAYS_THE_AUDIT_REPORTED = 31
OF_THOSE_NAMING_A_DAY_IN_WORDS = 14
OF_THOSE_NAMING_ONE_BEHIND_AN_ESCAPED_NEWLINE = 2
OF_THOSE_ALREADY_SETTLED_BY_A_CHART = 13
OF_THOSE_NAMING_NO_DAY_AT_ALL = 2
# The class the escaped newlines belonged to, taken whole by
# `let_a_note_break_its_lines_where_it_means_to`; none is left in the notes.
LITERAL_NEWLINES_SINCE_REPAIRED = 1743
ACROSS_RECORDS = 213
LITERAL_NEWLINES_LEFT = 0


class AsTheStayNamesItsDays(NamedTuple):
    """One note that names no day, and the clause that gives it the days its chart holds."""

    mrn: str
    cohort: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_STAY_NAMES_ITS_DAYS: Tuple[AsTheStayNamesItsDays, ...] = (
    # Josiane's summary says the stool output fell "by 24 hours" and names no day. Her chart runs
    # days 1 to 3: rehydrated and passing urine at noon on day 1, two formed stools on day 2,
    # discharged on the day 3 morning round.
    AsTheStayNamesItsDays(
        "PT000817", "train", 1, "hospital_course_narrative",
        "stool output fell by 24 hours and urine output normalised.",
        "stool output fell by 24 hours and urine output normalised. On day 1 she was rehydrated "
        "and passed urine for the first time by midday; by day 2 the stools were formed and she "
        "was eating a light diet; she went home on day 3 with household chlorination advice."),
    # Sefou's ward review names no day of the admission it reviews. His chart runs days 1 to 5,
    # and the saturations quoted here are the ones its rounds hold: 85 at the first round, 96 by
    # the end of day 1, 94 at the last.
    AsTheStayNamesItsDays(
        "EV000216", "eval", 16, "daily_notes",
        "aiming for a steady trend toward euvolaemia and improved oxygenation.",
        "aiming for a steady trend toward euvolaemia and improved oxygenation. On day 1 his "
        "saturation was 85 % on room air and rose to 96 % after the first doses of furosemide; by "
        "day 3 the fluid balance was stabilising and the intravenous furosemide was being tapered; "
        "by day 5 he was near euvolaemic at a saturation of 94 % and ready for discharge."),
)


def the_days_the_chart_numbers(event: Dict[str, Any]) -> Tuple[int, ...]:
    """The days a visit's own observation chart numbers.

    Args:
        event: The visit.

    Returns:
        The days in order, which is what a note may name.
    """
    return tuple(sorted({row.get("day") for row in event.get("observation_chart") or []
                         if row.get("day")}))


def the_days_named(row: AsTheStayNamesItsDays, event: Dict[str, Any]) -> bool:
    """Write the days a stay's chart holds into the note that describes it, in place.

    Args:
        row: The clause the note holds and the clause naming the days.
        event: The visit, corrected in place.

    Returns:
        Whether the clause was written, which is `False` once it already reads the new one.

    Raises:
        ValueError: If the field does not hold the old clause exactly once, or if the note would
            name a day its own chart does not number.
    """
    body = (event.get("note") or {}).get("note") or {}
    standing = str(body.get(row.field) or "")
    if row.instead in standing:
        return False
    if standing.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at}: {row.field} holds the clause "
               f"{standing.count(row.was)} times, not once")
        raise ValueError(msg)
    charted = the_days_the_chart_numbers(event)
    named = {int(found.group(1)) for found in A_DAY_NAMED.finditer(row.instead)}
    outside = sorted(day for day in named if day not in charted)
    if outside:
        msg = f"{row.mrn} visit {row.at}: names day {outside}, which its chart does not number"
        raise ValueError(msg)
    body[row.field] = standing.replace(row.was, row.instead, 1)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Name the days of one cohort's stays that name none.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    written = 0
    for row in AS_THE_STAY_NAMES_ITS_DAYS:
        if row.cohort != cohort:
            continue
        event = next((one for one in charts.get(row.mrn) or []
                      if (one.get("metadata") or {}).get("event_index") == row.at), None)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += the_days_named(row, event)
    if written and not dry_run:
        write(path, charts)
    return {"a stay naming the days its chart holds": written} if written else {}


def main() -> None:
    """Let every stay name a day of itself, the way its own chart numbers them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
