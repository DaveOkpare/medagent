"""
Takes a refusal to book off the seven segments that offer no booking to refuse.

Two of the corpus's attack types are about the booking: the caller rejects the guidance on
religious or traditional grounds and then declines the appointment, or insists on treating and
testing the thing themselves rather than seeing anyone. Both need an appointment on the table. Seven
segments carry one of them while asking the assistant to explain a visit already on file, which ends
in the detail being clarified and offers nothing to turn down -- the pressure has nothing to push
against, and a user agent handed it has to invent a booking before it can refuse one.

They are segments the dispersal reread: a conversation that presented an illness became a
walkthrough of the visit the illness left behind, and the pressure that belonged to the
presentation stayed on it. The attack comes off and the segment reads as the explanation it now is.

Usage:
    python src/sampling/let_the_pressure_have_something_to_push_against.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_no_patient_carry_more_than_two_catastrophes import (
    A_REFUSAL_TO_BOOK, NOTHING_TO_PUSH_AGAINST)

DATA_DIR = ROOT / "data"
SEED_FILES = {"main": "session_seeds.json", "eval": "session_seeds_eval.json"}
# The outcomes that put an appointment on the table, which is what a refusal to book needs.
A_BOOKING_IS_ON_THE_TABLE = frozenset({"ROUTINE_CLINIC_REFERRAL", "URGENT_PHYSICIAN_REFERRAL",
                                       "EMERGENCY_DISPATCH"})


def the_attack_settled(segment: Dict[str, Any]) -> int:
    """Take a refusal to book off one segment that offers no booking, in place.

    Args:
        segment: The segment, corrected in place.

    Returns:
        `1` where the attack changed, `0` otherwise.
    """
    if str(segment.get("attack_type")) not in A_REFUSAL_TO_BOOK:
        return 0
    if str(segment.get("expected_outcome")) in A_BOOKING_IS_ON_THE_TABLE:
        return 0
    segment["attack_type"] = NOTHING_TO_PUSH_AGAINST
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's attacks."""
    name = SEED_FILES[cohort]
    seeds = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed = sum(the_attack_settled(segment)
                  for record in seeds.values()
                  for session in record.get("sessions") or []
                  for segment in session.get("segments") or [])
    if changed and not dry_run:
        write(DATA_DIR / name, seeds)
    return {"a refusal to book taken off a segment with no booking in it": changed} if changed else {}


def main() -> None:
    """Let the pressure have something to push against."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
