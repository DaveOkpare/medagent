"""
Puts the weekday a brief names onto the one its own clock stamp holds.

A hundred and fourteen briefs name a weekday -- "she asks whether the clinic is open on Monday",
"the appointment offered is Thursday" -- and ninety-eight of them name a day that is not the one
the segment's own `when` stamp carries. The stamp is derived from the session's date and the
corpus's frozen calendar, so it is the authority; the brief was written before the session clock
ran, or before a later pass moved the session.

Only the weekday word changes. Where a brief names a different weekday because it is talking about
a *future* appointment rather than today, the word is still left alone unless it is the one the
stamp disagrees with: the pass replaces the weekday only when the brief names exactly one and the
stamp names another, which is the case the stamp can settle.

Run this after the segment clock.

Usage:
    python src/sampling/let_the_brief_name_the_day_the_clock_says.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "session_seeds_eval.json")}

A_WEEKDAY = re.compile(r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b")
# The fields a brief and its booking line are written in.
WHERE_A_DAY_IS_NAMED = ("details",)


def the_day_settled(segment: Dict[str, Any], whose_name: str) -> int:
    """Put one segment's brief onto the weekday its clock stamp holds, in place.

    Friday, Sunday and Monday are names people have, and the corpus has patients called them, so
    a weekday that is part of the patient's own name is left alone: it is not a day at all.

    Args:
        segment: The segment, corrected in place.
        whose_name: The patient's name, which a weekday may be part of.

    Returns:
        How many pieces of prose changed.
    """
    stamped = str((segment.get("when") or {}).get("weekday") or "")
    if not stamped:
        return 0
    theirs = set(A_WEEKDAY.findall(whose_name))
    changed = 0
    for field in WHERE_A_DAY_IS_NAMED:
        written = str(segment.get(field) or "")
        named = set(A_WEEKDAY.findall(written)) - theirs
        if len(named) != 1 or stamped in named:
            continue
        only = named.pop()
        # Bounded on a following capital, so a surname after the word marks it as a name.
        segment[field] = re.sub(rf"\b{only}\b(?![\s\u202f\u00a0]+[A-Z])", stamped, written)
        changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Put one cohort's briefs onto the weekdays their clock stamps hold."""
    patients_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    named = {patient["mrn_no"]: str(patient.get("name") or "") for patient in patients}
    settled = sum(the_day_settled(segment, named.get(mrn, ""))
                  for mrn, record in seeds.items()
                  for session in record.get("sessions") or []
                  for segment in session.get("segments") or [])
    if settled and not dry_run:
        write(DATA_DIR / seed_file, seeds)
    return {"a brief naming a day its own clock stamp contradicts": settled} if settled else {}


def main() -> None:
    """Let the brief name the day the clock says."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
