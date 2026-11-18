"""Let a fresh severe presentation not be prompted by running out of the tablets.

A brief says what brought the patient to the assistant today, drawn by `prompted_today` from the
patient's own life and blind to what the segment is about. One of the shared pool's motives, "they
have run out of the tablets they were managing on", needs only that the patient has a condition on
file, so it lands on a caustic ingestion, a rodenticide ingestion, a methanol poisoning and a
necrotising fasciitis as readily as on a refill question.

`let_a_dispatch_be_prompted_by_something_urgent` left it, and was right to for a dispatch as a
class: running out of the tablets is how a ketoacidosis and a hypertensive crisis begin, and
forty-three dispatches carry it legitimately. What it cannot be is the reason for contact when the
segment is a new problem of its own. A severe or life-threatening presentation that is brand new
(acuity "Acute / New Presentation", a new case or a new presentation read against a past visit) is
what brought the patient, and a brief that says the lapsed refill did is giving the conversation two
openings. Forty-four segments, thirty-nine train and five eval, are of that kind.

The clause is removed with its separator, as the two passes before this one remove theirs, because an
emergency needs no account of why today and choosing a different motive would be writing one.

Not touched: a chronic illness decompensating, where a lapsed refill is the story; a presentation
below severe; a walkthrough, a retrieval or an educational question, where nothing new is presented.

Usage:
    python src/sampling/let_a_fresh_severe_presentation_not_be_prompted_by_a_lapsed_refill.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import corpus_files
from data.corpus_files import read
from data.presentation_axes import _RAN_OUT_OF_TABLETS
from sampling.let_a_dispatch_be_prompted_by_something_urgent import SEED_FILES, the_clause_removed
from sampling.let_an_urgent_presentation_not_be_prompted_by_a_quiet_moment import (
    PRESENTING_TYPES, SEVERE_ENOUGH_TO_BE_URGENT)

DATA_DIR = ROOT / "data"
A_FRESH_PRESENTATION = "Acute / New Presentation"
# What the census found, so a sweep cannot quietly widen past the segments it was measured on.
WHAT_THE_CENSUS_FOUND = {"train": 39, "eval": 5}


def is_a_fresh_severe_presentation(segment: Dict[str, object]) -> bool:
    """Whether a segment is a brand-new problem, severe enough that it is the reason for contact."""
    return (str(segment.get("acuity")) == A_FRESH_PRESENTATION
            and str(segment.get("severity")) in SEVERE_ENOUGH_TO_BE_URGENT
            and str(segment.get("discussion_type", "")).startswith(PRESENTING_TYPES))


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the lapsed-refill motive out of one cohort's fresh severe presentations.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many clauses went, empty where none did.

    Raises:
        ValueError: If more clauses qualify than the census measured.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = read(path)
    moved = 0
    for record in seeds.values():
        for sitting in record.get("sessions") or []:
            for segment in filter(is_a_fresh_severe_presentation, sitting.get("segments") or []):
                details = segment.get("details") or ""
                if _RAN_OUT_OF_TABLETS in details:
                    segment["details"] = the_clause_removed(details, _RAN_OUT_OF_TABLETS)
                    moved += 1
    if moved > WHAT_THE_CENSUS_FOUND[cohort]:
        msg = (f"{cohort}: {moved} clauses is more than the {WHAT_THE_CENSUS_FOUND[cohort]} "
               f"measured, so what counts as a fresh presentation has changed and the pass stops")
        raise ValueError(msg)
    if moved and not dry_run:
        corpus_files.write(path, seeds)
    return {"a lapsed refill on a fresh severe presentation": moved} if moved else {}


def main() -> None:
    """Let no fresh severe presentation be prompted by a lapsed refill."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
