"""Let the phrasing style name the health literacy its patient has.

A linguistic profile is drawn once per patient (`conversation.linguistic_profile`) and its
`phrasing_style` ends in a clause naming the patient's health literacy: "vocabulary bounded by low health
literacy". The literacy was redrawn for 134 train and 79 eval patients after the profile was written, so
PT000078 is `High Health Literacy (Familiar with clinical concepts)` beside a style that says "bounded by low
health literacy" (16 high beside low, 59 medium beside low, 59 high beside medium in train; 37 medium beside
high, 28 medium beside low, 8 high beside low, 6 high beside medium in eval). The briefs already follow the
header: all 213 hold the clause their current literacy asks for (nothing for medium, the colloquial or the
clinical sentence for low or high), so only the profile was stale.

The pass rewrites that one clause from the patient's current literacy, in the generator's own words, and
keeps the rest of the profile: the register, the typo density, the message-length clause and the locale were
drawn on the old literacy too (80 train and 40 eval typo densities are what the old literacy gave, 2 eval
medium-literacy patients hold the high-literacy-only `Fluent` locale) and are left as the person's typing
habits, which a redrawn literacy does not retrain. A second run changes nothing. The evaluation pilot's copy
of the profile follows.

Usage:
    python src/sampling/let_the_phrasing_say_the_literacy_its_patient_has.py [--dry-run]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from data.corpus_files import read, write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("session_seeds.json", "patients.json"),
                "eval": ("session_seeds_eval.json", "patient_eval.json")}
PILOT_EXTRACT = "eval_pilot_40_sessions.json"
THE_LITERACY_CLAUSE = re.compile(r"vocabulary bounded by \w+ health literacy")


def literacy_word(patient: Dict[str, Any]) -> str:
    """The word the generator writes for a patient's health literacy.

    Args:
        patient: The patient, whose `health_literacy` reads `Low Health Literacy (...)` and the like.

    Returns:
        `low`, `medium` or `high`.
    """
    return str(patient["health_literacy"]).split()[0].lower()


def phrasing_with_literacy(phrasing: str, patient: Dict[str, Any]) -> str:
    """A phrasing style whose literacy clause names the patient's current literacy.

    Args:
        phrasing: The style as stored.
        patient: The patient.

    Returns:
        The style, unchanged where it already agrees or has no clause.
    """
    return THE_LITERACY_CLAUSE.sub(f"vocabulary bounded by {literacy_word(patient)} health literacy", phrasing)


def profile_settled(profile: Dict[str, Any], patient: Dict[str, Any]) -> int:
    """Settle one linguistic profile, in place.

    Args:
        profile: The profile, corrected in place.
        patient: The patient the profile belongs to.

    Returns:
        1 where the style was rewritten, else 0.
    """
    stored = str(profile.get("phrasing_style") or "")
    settled = phrasing_with_literacy(stored, patient)
    if settled == stored:
        return 0
    profile["phrasing_style"] = settled
    return 1


def settle_cohort(cohort: str, dry_run: bool) -> int:
    """Settle the profiles of one cohort.

    Args:
        cohort: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        How many profiles were rewritten.
    """
    seeds_file, patients_file = COHORT_FILES[cohort]
    seeds = read(DATA_DIR / seeds_file)
    people = {one["mrn_no"]: one for one in read(DATA_DIR / patients_file)}
    changed = sum(profile_settled(record["linguistic_profile"], people[mrn]) for mrn, record in seeds.items())
    if changed and not dry_run:
        write(DATA_DIR / seeds_file, seeds)
    return changed


def settle_pilot(dry_run: bool) -> int:
    """Settle the profiles the evaluation pilot's extract copies.

    Args:
        dry_run: Report without writing.

    Returns:
        How many copies were rewritten.
    """
    extract: List[Dict[str, Any]] = read(DATA_DIR / PILOT_EXTRACT)
    changed = sum(profile_settled(one["linguistic_profile"], one["patient"]) for one in extract)
    if changed and not dry_run:
        write(DATA_DIR / PILOT_EXTRACT, extract)
    return changed


def main() -> None:
    """Let every phrasing style name its patient's literacy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    report = {cohort: settle_cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES}
    report["pilot extract"] = settle_pilot(arguments.dry_run)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
