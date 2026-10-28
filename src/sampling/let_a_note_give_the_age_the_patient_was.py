"""Let a note give the age the patient was at the visit it describes.

A record states an age today and dates every visit by an offset, so the age at a visit is the one
derivable figure and the age in its prose is checkable against it. Across the corpus that check is
almost entirely clean: of 2,665 ages stated in years and 32 in months in the notes, 17 and 1 in the
plan summaries and 4 and 1 in the session briefs, two are wrong, and both are the age today reaching
back into a past visit.

PT000132 is ninety-four. His visit 16 is eighteen months back, when he was ninety-two, and its
subjective reads "his 94-year-old father". EV000187 is thirteen months old. Its visit 5 is five
months back, when he was eight months old, and its subjective reads "her 13-month-old son" -- the
same child's visits 3 and 4 put him at seven months, so the record itself says so twice over.

Each takes the age its own visit was at, in whole years and whole months, which is how the rest of
the corpus writes them.

Usage:
    python src/sampling/let_a_note_give_the_age_the_patient_was.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
RECORD_FILES = {"train": "patients.json", "eval": "patient_eval.json"}
A_FIGURE = re.compile(r"-?\d+(?:\.\d+)?")
DAYS_PER_YEAR = 365.25
DAYS_PER_MONTH = 30.44
DAYS_PER_WEEK = 7


class AsTheAgeIsGiven(NamedTuple):
    """One note giving the patient's age today rather than their age at the visit."""

    mrn: str
    at: int
    field: str
    was: str
    instead: str


AS_THE_AGE_IS_GIVEN: Dict[str, Tuple[AsTheAgeIsGiven, ...]] = {
    "train": (
        AsTheAgeIsGiven("PT000132", 16, "subjective",
                        "94‑year‑old", "92‑year‑old"),
    ),
    "eval": (
        AsTheAgeIsGiven("EV000187", 5, "subjective",
                        "13‑month‑old", "8‑month‑old"),
    ),
}


def the_figure_in(written: Any) -> Optional[float]:
    """The number in a recorded reading, or `None` where it holds none."""
    found = A_FIGURE.search(str(written if written is not None else ""))
    return float(found.group(0)) if found else None


def the_years_of(offset: Any) -> float:
    """How long before today a date offset is, in years, whatever unit it is written in."""
    written = str(offset or "")
    counted = the_figure_in(written) or 0.0
    if "month" in written:
        return counted * DAYS_PER_MONTH / DAYS_PER_YEAR
    if "week" in written:
        return counted * DAYS_PER_WEEK / DAYS_PER_YEAR
    if "year" in written:
        return counted
    return counted / DAYS_PER_YEAR


def the_age_at(event: Dict[str, Any], age_now: float) -> float:
    """The patient's age on the day of one visit, never below nothing.

    Args:
        event: One visit.
        age_now: The age the record states today.

    Returns:
        The age in years.
    """
    return max(0.0, age_now + the_years_of((event.get("metadata") or {}).get("date_offset")))


def the_visit_at(events: Any, at: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the event index it numbers itself with."""
    return next((event for event in events
                 if (event.get("metadata") or {}).get("event_index") == at), None)


def given(event: Dict[str, Any], row: AsTheAgeIsGiven) -> bool:
    """Write one note's age to the age its own visit was at, in place.

    Args:
        event: The visit whose note is rewritten in place.
        row: The field and the two readings of the age.

    Returns:
        Whether the field was written, which is `False` once it already reads the new age.

    Raises:
        ValueError: If the field does not state the old age exactly once.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = note.get(row.field) or ""
    if row.instead in written and row.was not in written:
        return False
    if written.count(row.was) != 1:
        msg = (f"{row.mrn} visit {row.at} {row.field} says {row.was!r} "
               f"{written.count(row.was)} times, not once")
        raise ValueError(msg)
    note[row.field] = written.replace(row.was, row.instead)
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's notes the ages their own visits were at.

    Raises:
        ValueError: If a measured visit is no longer in the cohort.
    """
    path = DATA_DIR / CHART_FILES[cohort]
    chart = json.loads(path.read_text(encoding="utf-8"))
    written = 0
    for row in AS_THE_AGE_IS_GIVEN[cohort]:
        event = the_visit_at(chart.get(row.mrn) or [], row.at)
        if event is None:
            msg = f"No visit {row.at} of {row.mrn}"
            raise ValueError(msg)
        written += given(event, row)
    if written and not dry_run:
        write(path, chart)
    return {"an age today reaching back into a past visit": written} if written else {}


def main() -> None:
    """Let every note give the age its own patient was at the visit it describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
