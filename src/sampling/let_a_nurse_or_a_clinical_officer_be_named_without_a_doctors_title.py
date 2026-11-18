"""Let a nurse, a midwife or a clinical officer be named without a doctor's title.

The corpus writes a note's author as `name` beside a `specialty`, and reserves `Dr.` for a doctor:
two thousand and thirty general clinical officers, four hundred and twenty-nine staff nurses and
every other nursing and clinical officer cadre are written with a bare name, "Damascene Tuyishime",
"Dossou Sacca". Thirty authors break that, twenty-nine of them credited to `Midwifery / Nursing`
and one to `General Clinical Officer`: "Dr. Immaculee Ndayisaba", "Dr. Zeinabou Diori",
"Dr. Jean Bosco". A midwife is not a doctor, and `let_a_health_centre_note_be_credited_to_its_own_cadre`
reads the title as the mark of one, so these thirty were also invisible to it.

Which of the two fields is the slip is decided by the rest of the record. Every one of the eighteen
names holds one cadre only, across every note it signs (Dr. Zeinabou Diori signs five, all as a
midwife, at a health centre and at a teaching hospital), and each is a woman bar the one clinical
officer. The notes are the same outpatient SOAP shape their untitled neighbours write. So the
specialty is the evidence and the title is the slip, and the title is what moves. The name, the sex,
the specialty and the facility tier are not touched, and nothing else in the corpus quotes the titled
form: it appears only in `author_role`.

Usage:
    python src/sampling/let_a_nurse_or_a_clinical_officer_be_named_without_a_doctors_title.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

A_DOCTORS_TITLE = re.compile(r"^Dr\.\s+")
# The cadres that are not doctors, as the corpus names them: every nurse, the midwives and every
# clinical officer.
NOT_A_DOCTOR = re.compile(r"nurs|midwi|clinical officer", re.I)


def is_a_titled_non_doctor(author: Dict[str, Any]) -> bool:
    """Whether a note's author holds a cadre that is not a doctor's and is titled as a doctor.

    Args:
        author: A note's `author_role`.

    Returns:
        `True` for a nurse, a midwife or a clinical officer written as `Dr.`.
    """
    return bool(NOT_A_DOCTOR.search(str(author.get("specialty") or ""))
                and A_DOCTORS_TITLE.match(str(author.get("name") or "")))


def the_title_dropped(author: Dict[str, Any]) -> bool:
    """Write a non-doctor author's name without the doctor's title, in place.

    Args:
        author: A note's `author_role`, corrected in place.

    Returns:
        Whether the name changed.
    """
    if not is_a_titled_non_doctor(author):
        return False
    author["name"] = A_DOCTORS_TITLE.sub("", author["name"])
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Drop the doctor's title from one cohort's nurses, midwives and clinical officers."""
    path = DATA_DIR / CHART_FILES[cohort]
    charts = read(path)
    moved: Counter = Counter()
    for events in charts.values():
        for event in events:
            author = (event.get("note") or {}).get("author_role") or {}
            specialty = str(author.get("specialty"))
            if the_title_dropped(author):
                moved[specialty] += 1
    if moved and not dry_run:
        write(path, charts)
    return {f"a titled author credited to {name}": count for name, count in moved.items()}


def main() -> None:
    """Let every nurse, midwife and clinical officer be named without a doctor's title."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
