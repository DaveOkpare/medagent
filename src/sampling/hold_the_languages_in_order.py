"""
Holds every language a patient speaks in one list, their own first.

A patient speaks more than one language, and which comes first matters: the tongue their name places
them among is the one they think in, and the rest are what the place they live asked of them. The
record held a single language and, for eleven patients, a second beside it in its own field. One
ordered list says the same thing and says it better -- Ayodele Afolabi speaks Yoruba, then Hausa.

Order is the whole point, so it is taken from the name rather than from whichever field happened to
hold what. Where a patient's name places them among a people whose tongue the corpus can write, that
tongue leads. Where it does not -- a Kenyan whose record has no word for Kikuyu, a patient whose name
this corpus cannot place -- what the record already called their language leads, because nothing
known contradicts it.

Usage:
    python src/sampling/hold_the_languages_in_order.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.naming_cultures import THE_TONGUE_OF, places_the_person

DATA_DIR = ROOT / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")
# The field that held the one other language, before one list held them all.
THE_OLD_SECOND = "second_language"


def spoken_by(patient: Dict[str, Any]) -> List[str]:
    """Every language this patient speaks, their own first and nothing listed twice.

    Args:
        patient: The patient's biodata entry.

    Returns:
        The ordered list.
    """
    held = patient.get("language")
    spoken = [held] if isinstance(held, str) else list(held or [])
    second = patient.get(THE_OLD_SECOND)
    if second and second not in spoken:
        spoken.append(second)
    theirs = THE_TONGUE_OF.get(places_the_person(str(patient.get("name") or "")) or "")
    leads = next((tongue for tongue in (theirs or ()) if tongue in spoken), None)
    ordered = ([leads] if leads else []) + [tongue for tongue in spoken if tongue != leads]
    return [tongue for position, tongue in enumerate(ordered) if tongue and tongue not in ordered[:position]]


def settled(patient: Dict[str, Any]) -> bool:
    """Put one patient's languages into one ordered list, in place.

    Args:
        patient: The patient's biodata entry, corrected in place.

    Returns:
        Whether anything changed.
    """
    ordered = spoken_by(patient)
    changed = patient.get("language") != ordered or THE_OLD_SECOND in patient
    patient["language"] = ordered
    patient.pop(THE_OLD_SECOND, None)
    return changed


def _cohort(path: Path, dry_run: bool) -> Tuple[int, int]:
    """Settle one cohort, returning (patients changed, patients speaking more than one)."""
    patients = json.loads(path.read_text(encoding="utf-8"))
    changed = sum(1 for patient in patients if settled(patient))
    several = sum(1 for patient in patients if len(patient["language"]) > 1)
    if not dry_run:
        write(path, patients)
    return changed, several


def main() -> None:
    """Put every patient's languages into one ordered list."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for filename in PATIENT_FILES:
        changed, several = _cohort(DATA_DIR / filename, arguments.dry_run)
        report[filename] = {"rewritten": changed, "speaking more than one": several}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
