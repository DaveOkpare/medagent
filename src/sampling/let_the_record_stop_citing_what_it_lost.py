"""
Stops a note pointing at an admission the record no longer holds.

A note that opens by setting the scene says what came before it: "5 weeks ago Claudine was in
intensive care with severe malaria, and that admission is the background to this consultation."
Ninety-four notes say something of that shape and twenty of them, across nineteen records, point at
an admission that is not there. The dispersals took it: when a surplus catastrophe moves to a patient
of its own, the admission leaves the donor's record and the sentence that referred to it stays
behind, so a visit is now read against an intensive care stay the record has no trace of.

The sentence is the whole of the claim and it is self-contained, so it goes. What it was doing --
telling a reader that something came before -- the visits that are still there do by being there.

Only a citation with nothing behind it is removed. The same sentence pointing at an admission the
record does hold is doing its job, and ninety-four minus twenty of them are.

Usage:
    python src/sampling/let_the_record_stop_citing_what_it_lost.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from jobs.common.date_offsets import parse_date_offset_days_ago

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# A sentence that sets the scene by pointing back at an admission, taken whole so that removing it
# leaves no half-sentence behind.
AN_ADMISSION_IS_CITED = re.compile(
    r"\s*\b(\d+)\s*(day|week|month|year)s?\s+ago\b[^.]{0,40}?\b(?:was|were)\b[^.]{0,30}?"
    r"(?:in intensive care|admitted to|brought in as an emergency|in hospital)[^.]{0,200}?\.", re.I)
DAYS_IN = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}
# Where the record keeps an admission, so that a citation can be checked against one.
AN_ADMISSION_HAPPENED_AT = re.compile(r"ICU|Inpatient|Emergency|Surgical", re.I)
# How far a cited admission may sit from a real one and still be that one. The citation rounds --
# "5 weeks ago" for 32 days -- and the visit dates are themselves written in months.
A_CITATION_POINTS_WITHIN_DAYS = 30.0


def _days_ago(encounter: Dict[str, Any]) -> Optional[float]:
    """When a visit happened, in days before today."""
    return parse_date_offset_days_ago(str((encounter.get("metadata") or {}).get("date_offset") or ""))


def _notes_of(encounter: Dict[str, Any]) -> Dict[str, Any]:
    """The written note's sections, which is where the scene is set."""
    return (encounter.get("note") or {}).get("note") or {}


def the_admissions_in(encounters: List[Dict[str, Any]]) -> List[float]:
    """When each admission in a record happened, in days before today.

    Args:
        encounters: The patient's visits.

    Returns:
        The days, one per admission.
    """
    return [days for encounter in encounters
            if (days := _days_ago(encounter)) is not None
            and AN_ADMISSION_HAPPENED_AT.search(
                str((encounter.get("metadata") or {}).get("setting") or ""))]


def is_on_file(cited: re.Match, asked_on: float, admissions: List[float]) -> bool:
    """Whether the admission a sentence points back at is one the record holds.

    Args:
        cited: The sentence, read for how far back it points.
        asked_on: How many days ago the visit making the citation happened.
        admissions: When each of the record's admissions happened.

    Returns:
        Whether an admission sits where the citation points.
    """
    back = asked_on + float(cited.group(1)) * DAYS_IN[cited.group(2).lower()]
    return any(abs(back - was) <= A_CITATION_POINTS_WITHIN_DAYS for was in admissions)


def citations_dropped(encounters: List[Dict[str, Any]]) -> int:
    """Take out every sentence pointing at an admission the record does not hold, in place.

    Args:
        encounters: The patient's visits.

    Returns:
        How many sentences were removed.
    """
    admissions = the_admissions_in(encounters)
    dropped = 0
    for encounter in encounters:
        asked_on = _days_ago(encounter)
        if asked_on is None:
            continue
        for section, written in _notes_of(encounter).items():
            if not isinstance(written, str):
                continue
            settled = AN_ADMISSION_IS_CITED.sub(
                lambda found: found.group(0) if is_on_file(found, asked_on, admissions) else "",
                written)
            if settled != written:
                _notes_of(encounter)[section] = settled.lstrip()
                dropped += 1
    return dropped


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Drop one cohort's citations of admissions it no longer holds."""
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    sentences = people = 0
    for encounters in emr.values():
        dropped = citations_dropped(encounters)
        sentences += dropped
        people += bool(dropped)
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"citations dropped": sentences, "patients": people}


def main() -> None:
    """Let every record stop pointing at an admission it no longer holds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
