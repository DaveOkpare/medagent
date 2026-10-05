"""
Settles an ethnicity that disagrees with the name the patient carries.

Forty evaluation patients are filed under one people while their name belongs to another: Emeka
Nnamdi is recorded Hausa, Tunde Balogun is recorded Hausa, Njeri Kamau is recorded Luo, Abena
Boateng is recorded Ga. In each the name is not ambiguous -- every part of it that places anyone at
all places this person among one people -- and the ethnicity names a different people of the same
country.

A name is the person. An ethnicity sampled beside it is a field, so where the two disagree the field
moves, exactly as `settle_the_ethnicity_to_the_person.py` decided for the four records it read.

What stops this being a rule about names alone is the rest of the record. Where the language the
patient speaks is the recorded ethnicity's own, three fields agree and only a given name differs --
Uche Yusuf, recorded Hausa, speaking Hausa, is a northern family who gave a child an Igbo name, and
nothing about that needs correcting. Those are left alone.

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
from data.naming_cultures import THE_LANGUAGE_OF, places_the_person, the_same_people

DATA_DIR = ROOT / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")


def corroborated_by_the_language(patient: Dict[str, Any]) -> bool:
    """Whether the language the patient speaks is the recorded ethnicity's own.

    Args:
        patient: The patient's biodata entry.

    Returns:
        Whether a second field already supports the ethnicity, so the name is the odd one out.
    """
    ethnicity = str(patient.get("sociocultural", {}).get("ethnicity") or "").strip()
    language = str(patient.get("language") or "").strip()
    return bool(language) and language.lower() in {ethnicity.lower(),
                                                   THE_LANGUAGE_OF.get(ethnicity, "").lower()}


def the_people_the_name_places(patient: Dict[str, Any]) -> Optional[str]:
    """The people this patient's name places them among, where that is not what is recorded.

    Args:
        patient: The patient's biodata entry.

    Returns:
        The people to record, or `None` when the name says nothing, when the record already says it
        -- including more precisely, as "Akan (Ashanti)" does -- or when the language the patient
        speaks overrules the name.
    """
    placed = places_the_person(str(patient.get("name") or ""))
    recorded = str(patient.get("sociocultural", {}).get("ethnicity") or "").strip()
    if placed is None or the_same_people(recorded, placed):
        return None
    return None if corroborated_by_the_language(patient) else placed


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
