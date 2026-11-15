"""Let a visit be seen at a facility that can run the tests it reports.

Every visit names the tier of the facility it was written at, in `note.author_role.facility_tier`,
and 5,130 of the main cohort's 7,394 visits and 909 of the eval's 2,184 say "Primary Health
Centre". Five hundred and four of the main cohort's and sixty-five of the eval's report a CT or an MRI, an arterial blood gas, a blood
culture or a troponin: a spinal MRI for a Pott's disease charted by a clinical officer at a primary
health centre, a blood gas at one, a culture at one. A primary health centre has none of the four.
The corpus's own district hospitals report each of them, 152 blood cultures and 259 scans in the
main cohort, and a district hospital's outpatient clinic is as ordinary a place for a clinical
officer to see a patient as a health centre's, so the visit is not wrong about what happened, only
about where.

The tier is the loose field and the investigation is what the note, the panel and the plan are
built on, so the tier moves and nothing else does: the setting, the author, the specialty and the
tests all stay. Only a Primary Health Centre moves. A private clinic can buy a scan, and a
district or teaching hospital can run them all.

The tier goes to the next one up, which is the lowest tier this corpus reports every one of the four
at.

Usage:
    python src/sampling/let_a_visit_be_seen_where_its_tests_can_be_run.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
EMR_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

A_PRIMARY_HEALTH_CENTRE = "Primary Health Centre"
A_DISTRICT_HOSPITAL = "District/General Hospital"
# What a primary health centre cannot run, as the panel or the imaging report writes it.
WHAT_A_HEALTH_CENTRE_CANNOT_RUN = re.compile(
    r"\bct\b|computed tomograph|\bmri\b|magnetic resonance|arterial blood gas|\babg\b|"
    r"blood culture|troponin", re.I)


def what_a_visit_reports(visit: Dict[str, Any]) -> str:
    """The panel and the imaging a visit reports, as one passage."""
    return json.dumps([visit.get("lab_results") or [], visit.get("imaging_results") or []])


def is_seen_where_it_cannot_be_run(visit: Dict[str, Any]) -> bool:
    """Whether a visit at a primary health centre reports a test one cannot run.

    Args:
        visit: One encounter.

    Returns:
        `True` when its tier is the health centre's and it reports one of the four.
    """
    author = (visit.get("note") or {}).get("author_role") or {}
    return (author.get("facility_tier") == A_PRIMARY_HEALTH_CENTRE
            and bool(WHAT_A_HEALTH_CENTRE_CANNOT_RUN.search(what_a_visit_reports(visit))))


def settled(visits: list) -> int:
    """Move every visit seen where its tests cannot be run, in place.

    Args:
        visits: One patient's encounters.

    Returns:
        How many moved.
    """
    moved = 0
    for visit in visits:
        if is_seen_where_it_cannot_be_run(visit):
            visit["note"]["author_role"]["facility_tier"] = A_DISTRICT_HOSPITAL
            moved += 1
    return moved


def _cohort(cohort: str, dry_run: bool) -> int:
    """Settle one cohort."""
    path = DATA_DIR / EMR_FILES[cohort]
    records = read(path)
    moved = sum(settled(visits) for visits in records.values())
    if moved and not dry_run:
        write(path, records)
    return moved


def main() -> None:
    """Let every visit be seen where its tests can be run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in EMR_FILES}))


if __name__ == "__main__":
    main()
