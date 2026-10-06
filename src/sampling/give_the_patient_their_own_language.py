"""
Gives every patient the language they speak at home, ahead of the one they speak in the street.

Seventy-two Rwandans were recorded speaking French, English or Swahili and not Kinyarwanda. Ibibio
patients had Pidgin, Kikuyu patients Swahili, Ewe patients Akan. None of those is wrong -- they are
the languages of the market and the clinic waiting room, and people do write in them -- but a record
that holds only those has left out the language the patient thinks in, and thinking is where a
symptom gets its first word.

So the mother tongue of the patient's own people leads, and whatever the record already held follows
it. Nothing is taken away: a Rwandan who was down as speaking French now speaks Kinyarwanda and
French, which is what a Rwandan who speaks French actually speaks.

A people whose language this corpus cannot name keeps exactly what it had. That is the honest
answer: adding a language nobody can spell helps nobody.

Usage:
    python src/sampling/give_the_patient_their_own_language.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from data.naming_cultures import THE_MOTHER_TONGUE_OF

DATA_DIR = ROOT / "data"
PATIENT_FILES = ("patients.json", "patient_eval.json")


def mother_tongue_of(patient: Dict[str, Any]) -> str:
    """The language this patient's people speak at home, where the corpus can name it."""
    ethnicity = str((patient.get("sociocultural") or {}).get("ethnicity") or "").strip()
    return THE_MOTHER_TONGUE_OF.get(ethnicity, "")


def spoken_by(patient: Dict[str, Any]) -> List[str]:
    """Every language this patient speaks, the one they think in first.

    Args:
        patient: The patient's biodata entry.

    Returns:
        The ordered list, with nothing taken away and nothing listed twice.
    """
    held = patient.get("language")
    spoken = [held] if isinstance(held, str) else list(held or [])
    theirs = mother_tongue_of(patient)
    ordered = ([theirs] if theirs else []) + [tongue for tongue in spoken if tongue != theirs]
    return [tongue for at, tongue in enumerate(ordered) if tongue and tongue not in ordered[:at]]


def settled(patient: Dict[str, Any]) -> bool:
    """Put this patient's languages in order, in place, and say whether anything moved."""
    ordered = spoken_by(patient)
    changed = patient.get("language") != ordered
    patient["language"] = ordered
    return changed


def _cohort(path: Path, dry_run: bool) -> Tuple[int, int, int]:
    """Settle one cohort: (patients changed, given their own tongue, left as they were)."""
    patients = json.loads(path.read_text(encoding="utf-8"))
    changed = sum(1 for patient in patients if settled(patient))
    theirs = sum(1 for patient in patients if mother_tongue_of(patient))
    if not dry_run:
        write(path, patients)
    return changed, theirs, len(patients) - theirs


def main() -> None:
    """Give every patient the language of their own people, where the corpus can name it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {}
    for filename in PATIENT_FILES:
        changed, theirs, unnamed = _cohort(DATA_DIR / filename, arguments.dry_run)
        report[filename] = {"rewritten": changed, "with a mother tongue this corpus names": theirs,
                            "left as they were": unnamed}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
