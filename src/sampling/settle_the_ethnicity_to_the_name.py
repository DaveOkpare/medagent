"""
Settles an ethnicity that disagrees with the name the patient carries.

Forty evaluation patients are filed under one people while their name belongs to another: Emeka
Nnamdi is recorded Hausa, Tunde Balogun is recorded Hausa, Njeri Kamau is recorded Luo, Abena
Boateng is recorded Ga. In each the name is not ambiguous -- every part of it that places anyone at
all places this person among one people -- and the ethnicity names a different people of the same
country.

A name is the person. An ethnicity sampled beside it is a field, so where the two disagree the field
moves, exactly as `settle_the_ethnicity_to_the_person.py` decided for the four records it read.

The language the patient speaks does not overrule the name. Uche is an Igbo name, and a record that
gives it a Hausa ethnicity and a Hausa tongue has drawn two fields away from the person rather than
one; `settle_the_language_to_the_name.py` brings the tongue back afterwards.

Usage:
    python src/sampling/settle_the_ethnicity_to_the_name.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.naming_cultures import places_the_person, the_same_people

DATA_DIR = ROOT / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")


def the_people_the_name_places(patient: Dict[str, Any]) -> Optional[str]:
    """The people this patient's name places them among, where that is not what is recorded.

    Args:
        patient: The patient's biodata entry.

    Returns:
        The people to record, or `None` when the name says nothing, or when the record already says
        it -- including more precisely, as "Akan (Ashanti)" does.
    """
    placed = places_the_person(str(patient.get("name") or ""))
    recorded = str(patient.get("sociocultural", {}).get("ethnicity") or "").strip()
    return None if placed is None or the_same_people(recorded, placed) else placed


def settled(patient: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """Bring one patient's ethnicity onto the name they carry, in place.

    Only the ethnicity moves. A language taken from the old ethnicity would have to move with it,
    but such a record never reaches here: a language that is the recorded ethnicity's own is the
    second field agreeing with it, and that is exactly what makes the name the odd one out.

    Args:
        patient: The patient's biodata entry, corrected in place.

    Returns:
        (the patient's name, the ethnicity that was recorded, the one now recorded), or `None` when
        nothing moved.
    """
    placed = the_people_the_name_places(patient)
    if placed is None:
        return None
    was = patient["sociocultural"]["ethnicity"]
    patient["sociocultural"]["ethnicity"] = placed
    return patient["name"], was, placed


def _cohort(path: Path, dry_run: bool) -> List[Tuple[str, str, str]]:
    """Settle one cohort, returning what moved."""
    patients = json.loads(path.read_text(encoding="utf-8"))
    moved = [move for move in (settled(patient) for patient in patients) if move]
    if not dry_run:
        write(path, patients)
    return moved


def main() -> None:
    """Settle every ethnicity the patient's own name contradicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for filename in PATIENT_FILES:
        moved = _cohort(DATA_DIR / filename, arguments.dry_run)
        report[filename] = {"settled": len(moved),
                            "examples": [f"{name}: {was} -> {now}" for name, was, now in moved[:5]]}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
