"""
Settles an ethnicity drawn independently of the person it describes.

Four records are filed as Hausa while everything else about them is southern Nigerian. Uche Nnamdi,
Obinna Okonkwo and Folake Okonkwo carry Igbo family names; Adaeze Adewale carries a Yoruba one. All
four worship in the Celestial Church of Christ, which is a Yoruba foundation with a southern
membership, and one of them is recorded as speaking Igbo. The Hausa are a northern, overwhelmingly
Muslim people, and nothing else in these records points north.

Four fields describe one person. Where three of them agree, the fourth is the one that was drawn
separately, so the ethnicity is taken from the family name the patient already carries rather than
the name being changed to match the ethnicity. A record whose language was itself taken from the old
ethnicity moves with it; a language chosen independently of it, English or Pidgin, stays as it is.

Nothing else moves. A Hausa patient who is Catholic keeps both, because Christian minorities are real
in every one of these peoples; only a church belonging to one people recorded for another is read as
a contradiction.

Usage:
    python src/sampling/settle_the_ethnicity_to_the_person.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.patient_biodata_coherence import coherent_ethnicity, coherent_language

DATA_DIR = ROOT / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")


def settled(patient: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """Bring one patient's ethnicity, and any language taken from it, onto the person, in place.

    Args:
        patient: The patient's biodata entry, corrected in place.

    Returns:
        One entry per field changed, as (field, before, after).
    """
    sociocultural = patient.get("sociocultural") or {}
    was = str(sociocultural.get("ethnicity") or "")
    now = coherent_ethnicity(str(patient.get("name") or ""), was,
                             str(sociocultural.get("religion") or ""))
    if now == was:
        return []
    sociocultural["ethnicity"] = now
    changed = [("ethnicity", was, now)]
    spoke = str(patient.get("language") or "")
    speaks = coherent_language(spoke, was, now)
    if speaks != spoke:
        patient["language"] = speaks
        changed.append(("language", spoke, speaks))
    return changed


def settle_file(name: str, dry_run: bool) -> Dict[str, List[Tuple[str, str, str]]]:
    """Settle every ethnicity in one cohort file.

    Args:
        name: The patient file to correct.
        dry_run: When set, report without writing.

    Returns:
        Record number to the fields that changed.
    """
    patients = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    changed = {}
    for patient in patients:
        fields = settled(patient)
        if fields:
            changed[patient["mrn_no"]] = fields
    if not dry_run and changed:
        write(DATA_DIR / name, patients)
    return changed


def main() -> None:
    """Settles an ethnicity drawn independently of the person it describes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name in PATIENT_FILES:
        changed = settle_file(name, arguments.dry_run)
        print(f"{name}: {len(changed)} patients settled")
        for mrn, fields in sorted(changed.items()):
            for field, was, now in fields:
                print(f"  {mrn}  {field}: {was} -> {now}")


if __name__ == "__main__":
    main()
