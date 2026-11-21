"""Let a note use the age word its patient is.

A note names its patient's age by a word as well as a number -- "young man", "toddler", "child of this
age" -- and four visits use the word of another age group from the one the header gives. A search of every
note for a young, a childish or an infant's word against the age on the day, outside the ones that mean a
patient's own past ("headaches like these as a young woman", EV000185), finds exactly these:

- PT000760's first visit (51.2) and PT001080's (73.9) examine "a febrile, disoriented young man" and "a
  febrile, jaundiced young man". Both are men of an age that the word does not fit; the clause is a
  description of illness, and loses nothing by being "a febrile ... man".
- PT001418's first visit (33.8, a woman) reads a pinhole acuity "consistent with myopic error in a child
  of this age", which is a sentence about a child.
- PT000779's first visit (76.7, a woman) is a discharge narrative whose vitals are an infant's (87/50, a
  pulse of 130 and a respiratory rate of 36 on arrival) and whose prose follows them: she is "brought to
  the primary health centre by her mother", her vitals are "within normal limits for a toddler", and her
  anaemia is "chronic anaemia of her age". The record gives her an adult child as her proxy and no
  motherhood in her header, so a relative brought her, and the figures are left as the chart has them while
  the words say what the age is.

Each row is held by what it holds now, so a repaired sentence reports nothing.

Usage:
    python src/sampling/let_a_note_use_the_age_word_its_patient_is.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sampling.correct_each_record import HandRow, correct_each_record, rewritten_by_hand, tallied

# The visit each sentence sits in, the words it holds, and the words of the age its patient is.
THE_ROWS: Tuple[HandRow, ...] = (
    ("PT000760", 1, "febrile, disoriented young man", "febrile, disoriented man"),
    ("PT001080", 1, "febrile, jaundiced young man", "febrile, jaundiced man"),
    ("PT001418", 1, "consistent with myopic error in a child of this age", "consistent with myopic error"),
    ("PT000779", 1, "brought to the primary health centre by her mother",
     "brought to the primary health centre by a relative"),
    ("PT000779", 1, "consistent with chronic anaemia of her age", "consistent with chronic anaemia"),
    ("PT000779", 1, "within normal limits for a toddler", "within normal limits for her age"))


def the_visit_settled(visit: Dict[str, Any]) -> int:
    """Write each age word of a visit as the age its patient is, in place.

    Args:
        visit: One visit, corrected in place.

    Returns:
        How many passages changed.
    """
    return rewritten_by_hand({}, visit, THE_ROWS)


def correct(patient: Dict[str, Any], visits: List[Dict[str, Any]]) -> Dict[str, int]:
    """Settle the age words of one record.

    Args:
        patient: The patient (unused: the rows are held by the visit).
        visits: The patient's visits, corrected in place.

    Returns:
        How many passages changed.
    """
    return tallied({"passages written in their patient's age": sum(the_visit_settled(v) for v in visits)})


def main() -> None:
    """Let a note use the age word its patient is."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    print(json.dumps(correct_each_record(correct, parser.parse_args().dry_run), indent=1))


if __name__ == "__main__":
    main()
