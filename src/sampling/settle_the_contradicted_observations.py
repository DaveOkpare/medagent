"""
Settles the three visits where a note and the record disagree about every observation at once.

The sweep that holds a note to the record corrects a figure only when the rest of that note's
observations agree with it, because then one number plainly drifted. Three visits are not like that:
every figure differs, so nothing says which side is the visit. Each was read, and each is settled
here with the reason, because no rule decides them -- the clinical story does.

    PT000170, a three-year-old admitted with mastoiditis. The note writes a blood pressure of 42/56
    where the record holds 95/56. A systolic of 42 in a three-year-old is a child being resuscitated,
    and this one was treated with ceftriaxone and walked out eating normally. The note is wrong.

    EV000260, a shoulder reviewed five days after reduction. Every figure is a unit or two off the
    record and nothing in the visit turns on any of them. The record is the record.

    EV000134, enteric fever reviewed after treatment. Here the note is right and the record is not.
    The note says the fever has settled, examines the patient as afebrile, and writes 37.0 C. The
    record holds 38.6 C -- and a pulse of 55 beside it, which is not what a temperature of 38.6 does
    to a pulse. A record that contradicts its own visit is corrected from the visit.

Usage:
    python src/sampling/settle_the_contradicted_observations.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.hold_the_note_to_its_observations import (
    HOW_A_NOTE_WRITES_IT,
    _prose_of,
    _written_in,
    contradicted,
    restate_every_contradicted_figure,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "emr.json", "eval": "emr_eval.json"}

# The visits where the record is the visit and the note drifted away from it.
THE_RECORD_IS_RIGHT = (("train", "PT000170", 1), ("eval", "EV000260", 1))
# The visits where the note is the visit and the record contradicts it.
THE_NOTE_IS_RIGHT = (("eval", "EV000134", 1),)


def _visit(encounters: List[Dict[str, Any]], event_index: int) -> Dict[str, Any]:
    """One visit of a record, by the index it carries."""
    return next(encounter for encounter in encounters
                if (encounter.get("metadata") or {}).get("event_index") == event_index)


def corrected_from_the_note(encounter: Dict[str, Any]) -> List[str]:
    """Put the observations the note states into the record, where the note is the visit.

    Args:
        encounter: The visit, rewritten in place.

    Returns:
        The observations that moved.
    """
    prose, moved = _prose_of(encounter), []
    for field in contradicted(encounter):
        written = _written_in(prose, field)
        if not written:
            continue
        encounter["vitals"][field] = _as_the_record_holds_it(field, written[0])
        moved.append(field)
    return moved


def _as_the_record_holds_it(field: str, written: str) -> Any:
    """One figure the note states, in the type the record stores it as."""
    if field == "BP":
        return written.replace(" ", "")
    number = float(written)
    return number if field == "Temp_celsius" else int(number)


def _settled(cohort: str, emr: Dict[str, List[Dict[str, Any]]]) -> Tuple[int, int]:
    """Settle one cohort's judged visits, returning (figures restated, observations corrected)."""
    restated = sum(restate_every_contradicted_figure(_visit(emr[mrn], index))
                   for named, mrn, index in THE_RECORD_IS_RIGHT if named == cohort)
    corrected = sum(len(corrected_from_the_note(_visit(emr[mrn], index)))
                    for named, mrn, index in THE_NOTE_IS_RIGHT if named == cohort)
    return restated, corrected


def main() -> None:
    """Settle every judged visit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for cohort, filename in COHORT_FILES.items():
        path = DATA_DIR / filename
        emr = json.loads(path.read_text(encoding="utf-8"))
        restated, corrected = _settled(cohort, emr)
        if not arguments.dry_run:
            write(path, emr)
        report[cohort] = {"note restated from the record": restated,
                          "record corrected from the note": corrected}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
