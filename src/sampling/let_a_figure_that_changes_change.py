"""
Repairs the seventy-one figures a note says changed into a number equal to itself.

Varying the measurements that too many patients shared replaced each figure wherever it appeared,
and a note that traces a measurement over an admission names it twice: once on arrival and once at
discharge. Replacing both with the same value left sentences that report a change to the number
already there -- "creatinine fell from 53 µmol/L on Day 1 to 53 µmol/L", "platelet count fell from
127 ×10⁹/L to 127 ×10⁹/L" -- and ranges with no width, "creatinine 81-81 µmol/L", "chronic kidney
disease stage 4-4".

Nothing is invented to repair them. Two readings of one figure that are equal say the measurement
did not move, so the sentence says that: it was unchanged at the value it holds, and a range of one
number is that number. A stage written twice is a stage.

Left alone: the rules clinicians teach by their numbers. The twenty-twenty-twenty rule for screen
breaks and the fifteen-fifteen rule for hypoglycaemia are named after repeated figures, and neither
is a measurement of anybody.

Usage:
    python src/sampling/let_a_figure_that_changes_change.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
EMR_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

_GAP = r"[\s\u202f\u00a0]*"
_SPACE = r"[\s\u202f\u00a0]+"
_HYPHEN = r"[\u2010-\u2015-]"
# A unit as the notes write it. A full stop inside it is part of it -- "1.73 m²" -- and a full stop
# at the end of it ends the sentence, so one is only taken where more of the unit follows.
_UNIT_LETTER = r"[a-zA-Zµ×0-9⁰¹²³⁴⁵⁶⁷⁸⁹/^]"
_UNIT = rf"(?:[%°]|{_UNIT_LETTER}+(?:[./]{_UNIT_LETTER}+)*)"
# How a note says a measurement moved: as a verb, as a participle, or as a noun, with the adverbs
# and directions that go with each.
_HOW_FAR = rf"(?:{_SPACE}(?:gradually|modestly|slightly|steadily|further|slowly|down|up))*"
# A finite verb carries the sentence, so what replaces it has to carry it too: "Creatinine
# remained at 73 µmol/L". A participle hangs off a noun, where only a modifier fits: "with
# creatinine unchanged at 73 µmol/L".
_MOVED = r"(?:fell|rose|increased|decreased|declined|dropped|climbed|improved|went|changed)"
_MOVING = (r"(?:falling|rising|increasing|decreasing|declining|dropping|climbing|improving"
           r"|trending|recovering|reducing|reduced|normalised|normalized|recovered)")
_A_MOVEMENT = (rf"(?:[Aa]|[Tt]he){_SPACE}(?:(?:gradual|modest|slight|steady|slow){_SPACE})?"
               rf"(?:reduction|decline|fall|rise|increase|decrease|improvement)"
               rf"|(?:gradual|modest|slight|steady|slow){_SPACE}"
               rf"(?:reduction|decline|fall|rise|increase|decrease|improvement)")
# When the first reading was taken, which a note writes either in brackets or in the open.
_WHEN_IT_WAS_TAKEN = (rf"(?:{_SPACE}(?:\([^()]{{1,24}}\)"
                      rf"|(?:on|at|by){_SPACE}(?:admission|arrival|baseline|presentation|"
                      rf"discharge|Day{_GAP}\d+)))?")
# The two readings are named rather than numbered, because the backreference has to hold whichever
# groups the phrase in front of it opens with.
_FROM_ONE_TO_THE_SAME = (rf"from{_SPACE}(?P<figure>\d+(?:\.\d+)?)(?P<unit>{_GAP}{_UNIT})?"
                         rf"{_WHEN_IT_WAS_TAKEN}{_SPACE}to{_SPACE}(?P=figure)(?![\d.])"
                         rf"(?P<later>{_GAP}{_UNIT})?")

# "creatinine fell from 53 µmol/L (Day 1) to 53 µmol/L" -> "creatinine remained at 53 µmol/L"
A_MOVE_TO_THE_SAME_FIGURE = re.compile(rf"\b{_MOVED}{_HOW_FAR}{_SPACE}{_FROM_ONE_TO_THE_SAME}")
# "creatinine trending down from 73 µmol/L to 73 µmol/L" -> "creatinine unchanged at 73 µmol/L"
A_MOVEMENT_HANGING_OFF_A_NOUN = re.compile(rf"\b{_MOVING}{_HOW_FAR}{_SPACE}{_FROM_ONE_TO_THE_SAME}")
# "a gradual reduction in creatinine from 101 µmol/L to 101 µmol/L"
A_MOVEMENT_NAMED_AS_A_NOUN = re.compile(
    rf"\b(?:{_A_MOVEMENT}){_SPACE}in{_SPACE}(?P<named>[a-zA-Z][\w\s\u202f]{{0,24}}?){_SPACE}"
    rf"{_FROM_ONE_TO_THE_SAME}")
# "from 522 to 522" with nothing in front of it naming a movement.
A_RANGE_WRITTEN_AS_A_MOVE = re.compile(rf"\b{_FROM_ONE_TO_THE_SAME}")
# "81-81 µmol/L", and "stage 4-4". A longer chain of figures is a rule named after them, not a range.
A_RANGE_OF_ONE_FIGURE = re.compile(
    rf"(?<![\d.\u2010-\u2015-])(\d+(?:\.\d+)?){_GAP}{_HYPHEN}{_GAP}\1"
    rf"(?![\d.]|{_GAP}{_HYPHEN}{_GAP}\d|{_SPACE}rule)")

# How a sentence reads once the two readings of its figure turn out to be one.
IT_DID_NOT_MOVE = "remained at {figure}{unit}"
IT_WAS_THE_SAME_THROUGHOUT = "{named} unchanged at {figure}{unit}"
NO_MOVEMENT_AT_ALL = "unchanged at {figure}{unit}"


def _said(found: re.Match, reading: str, **extra: str) -> str:
    """One trend sentence rewritten to say the measurement did not move.

    The aside between the two readings dates the first of them -- "(Day 1)", "on admission" -- and
    a measurement that did not move has no first reading to date, so it goes with it.
    """
    held = found.groupdict()
    said = reading.format(figure=held["figure"], unit=held["unit"] or held["later"] or "", **extra)
    # A phrase that opened a sentence is replaced by one that has to open it too.
    return said[:1].upper() + said[1:] if found.group(0)[:1].isupper() else said


def the_figures_that_did_not_move(prose: str) -> Tuple[str, int]:
    """One passage with every change to an equal figure written as the absence of a change.

    Args:
        prose: The passage as the note holds it.

    Returns:
        The passage, and how many figures changed.
    """
    changed = 0
    for pattern, reading, names in ((A_MOVE_TO_THE_SAME_FIGURE, IT_DID_NOT_MOVE, False),
                                    (A_MOVEMENT_HANGING_OFF_A_NOUN, NO_MOVEMENT_AT_ALL, False),
                                    (A_MOVEMENT_NAMED_AS_A_NOUN, IT_WAS_THE_SAME_THROUGHOUT, True),
                                    (A_RANGE_WRITTEN_AS_A_MOVE, NO_MOVEMENT_AT_ALL, False)):
        prose, moved = pattern.subn(
            lambda found, reading=reading, names=names: _said(
                found, reading,
                **({"named": found.group("named").strip()} if names else {})), prose)
        changed += moved
    prose, ranges = A_RANGE_OF_ONE_FIGURE.subn(lambda found: found.group(1), prose)
    return prose, changed + ranges


def the_prose_settled(held: Any) -> Tuple[Any, int]:
    """Every figure written about a patient, with the ones that did not move saying so.

    Args:
        held: A visit, or any part of one.

    Returns:
        The part, and how many figures changed.
    """
    if isinstance(held, str):
        return the_figures_that_did_not_move(held)
    if isinstance(held, dict):
        changed = 0
        for key, value in held.items():
            held[key], moved = the_prose_settled(value)
            changed += moved
        return held, changed
    if isinstance(held, list):
        changed = 0
        for position, value in enumerate(held):
            held[position], moved = the_prose_settled(value)
            changed += moved
        return held, changed
    return held, 0


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's unmoved figures. Only the notes are read; a metadata date offset and a
    dispatch determinant code hold numbers that look like measurements."""
    name = EMR_FILES[cohort]
    emr = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed = 0
    for encounters in emr.values():
        for encounter in encounters:
            for field in ("note", "lab_results", "imaging_results"):
                encounter[field], moved = the_prose_settled(encounter.get(field))
                changed += moved
    if changed and not dry_run:
        write(DATA_DIR / name, emr)
    return {"a figure said to change into itself, written as unchanged": changed} if changed else {}


def main() -> None:
    """Let a figure that changes change."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in EMR_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
