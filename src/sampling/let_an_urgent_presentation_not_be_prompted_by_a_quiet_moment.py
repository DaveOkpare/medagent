"""Let an urgent presentation not be prompted by a quiet moment.

`let_a_dispatch_be_prompted_by_something_urgent` took the motives that say nothing is happening out
of the segments that end in an ambulance, and left the tier below alone. It should not have left
all of it. A brief says what brought the patient here today, drawn from the patient's life and
blind to severity, so a severe new presentation that ends in an urgent physician referral carries
the same two quiet clauses as a refill question:

    nothing new -- they simply had airtime and a quiet moment
    they had a quiet hour at the stall for the first time in a week

A patient presenting with something severe, and referred urgently for it, did not come because
nothing was new. The reviewer's reading of the corpus holds below an emergency as well as at one,
for the same reason: an urgent referral needs an account of why today, and "nothing new" is not
one. Eighty-three train and fourteen eval clauses sit on a severe or life-threatening presentation
that was referred urgently, seventy-four and nine of them the first.

The clause is removed with its separator, as the dispatch pass removes it, because removing is what
the record supports and choosing a different motive would be writing one. What stays is every
other motive, an event coming up included: an urgent referral may follow a trip or a form without
the trip being the reason it is urgent, which an ambulance cannot.

Not touched: a walkthrough or a retrieval, where the patient is asking about a visit that is
already over and "nothing new" is exactly right, and a presentation below severe, where a quiet
moment is as good a reason as any.

Usage:
    python src/sampling/let_an_urgent_presentation_not_be_prompted_by_a_quiet_moment.py [--dry-run]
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
from sampling.let_a_dispatch_be_prompted_by_something_urgent import (
    SEED_FILES, WHAT_AN_EMERGENCY_DENIES, the_clause_removed)

DATA_DIR = ROOT / "data"
AN_URGENT_REFERRAL = "URGENT_PHYSICIAN_REFERRAL"
PRESENTING_TYPES = ("New Case Presentation", "New Presentation Contextually Grounded")
SEVERE_ENOUGH_TO_BE_URGENT = ("Severe", "Life Threatening")
# The two clauses of the dispatch pass's list that say nothing is happening; the rest of that list
# is an event or a decision for later, which an urgent referral can follow.
THE_QUIET_MOMENTS = (WHAT_AN_EMERGENCY_DENIES[0], WHAT_AN_EMERGENCY_DENIES[4])
# What the census found, so a sweep cannot quietly widen past the motives it was measured on.
WHAT_THE_CENSUS_FOUND = {"train": 83, "eval": 14}


def is_an_urgent_presentation(segment: Dict[str, object]) -> bool:
    """Whether a segment is a severe presentation referred urgently."""
    return (str(segment.get("expected_outcome")) == AN_URGENT_REFERRAL
            and str(segment.get("severity")) in SEVERE_ENOUGH_TO_BE_URGENT
            and str(segment.get("discussion_type", "")).startswith(PRESENTING_TYPES))


def the_quiet_moments_in(details: str) -> tuple:
    """Which quiet-moment motives one brief carries."""
    return tuple(clause for clause in THE_QUIET_MOMENTS if clause in details)


def _settle(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Take the quiet-moment motives out of one cohort's urgent presentations.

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
            for segment in filter(is_an_urgent_presentation, sitting.get("segments") or []):
                details = segment.get("details") or ""
                for clause in the_quiet_moments_in(details):
                    details = the_clause_removed(details, clause)
                    moved += 1
                segment["details"] = details
    if moved > WHAT_THE_CENSUS_FOUND[cohort]:
        msg = (f"{cohort}: {moved} clauses is more than the {WHAT_THE_CENSUS_FOUND[cohort]} "
               f"measured, so what counts as a quiet moment has changed and the pass stops")
        raise ValueError(msg)
    if moved and not dry_run:
        corpus_files.write(path, seeds)
    return {"a quiet moment on an urgent presentation": moved} if moved else {}


def main() -> None:
    """Let no urgent presentation be prompted by a quiet moment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _settle(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
