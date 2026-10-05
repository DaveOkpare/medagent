"""
Gives a patient their own people's tongue, and keeps the one they were carrying as a second language.

Eleven patients carry a name from one people and speak the language of another: Uche Yusuf speaks
Hausa, Folake Afolabi speaks Igbo, Yetunde Adewale speaks Igbo. Nobody's first language is a
neighbour's, and the language was drawn beside the name rather than from it, so the tongue follows
the name.

Nothing is thrown away. The language the record held becomes the patient's second language, which is
what it realistically was: people in these cities do speak the tongue of the place they live
alongside the one they grew up with.

A language belonging to nobody in particular -- English, Pidgin, Swahili, French, Arabic -- is not
another people's tongue and is left exactly where it is. Writing to a health service in English says
nothing about who a person is, and most of this corpus does. Nor is a regional lingua franca moved:
a Tiv patient writing Hausa, an Ewe patient writing Fon, a Ga patient writing Akan are each using
the language their own region reaches for, and the corpus has no word for their own.

Usage:
    python src/sampling/settle_the_language_to_the_name.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.naming_cultures import A_PEOPLES_OWN_TONGUE, THE_TONGUE_OF, places_the_person

DATA_DIR = ROOT / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")


def another_peoples_tongue(patient: Dict[str, Any]) -> Optional[str]:
    """The tongue this patient should be speaking, where the one recorded belongs to someone else.

    Args:
        patient: The patient's biodata entry.

    Returns:
        The people's own tongue, or `None` when the recorded language is theirs already, belongs to
        nobody in particular, or is the only one their region has a word for.
    """
    placed = places_the_person(str(patient.get("name") or ""))
    spoken = str(patient.get("language") or "")
    if placed is None or spoken not in A_PEOPLES_OWN_TONGUE:
        return None
    theirs = THE_TONGUE_OF.get(placed)
    return None if not theirs or spoken in theirs else theirs[0]


def settled(patient: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """Give one patient their own tongue, keeping the one recorded as their second, in place.

    Args:
        patient: The patient's biodata entry, corrected in place.

    Returns:
        (the patient's name, the language that was recorded, the one now recorded), or `None` when
        nothing moved.
    """
    theirs = another_peoples_tongue(patient)
    if theirs is None:
        return None
    was = patient["language"]
    patient["language"] = theirs
    patient["second_language"] = was
    return patient["name"], was, theirs


def _cohort(path: Path, dry_run: bool) -> List[Tuple[str, str, str]]:
    """Settle one cohort, returning what moved."""
    patients = json.loads(path.read_text(encoding="utf-8"))
    moved = [move for move in (settled(patient) for patient in patients) if move]
    if not dry_run:
        write(path, patients)
    return moved


def main() -> None:
    """Settle every tongue that belongs to a people the patient is not from."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for filename in PATIENT_FILES:
        moved = _cohort(DATA_DIR / filename, arguments.dry_run)
        report[filename] = {"settled": len(moved),
                            "examples": [f"{name}: {was} -> {now}, {was} kept as a second language"
                                         for name, was, now in moved[:4]]}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
