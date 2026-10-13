"""
Gives fifty-five records back their own patient's name, where a donor's name came with the illness.

Where a conversation or an illness could not stay with the patient it was written for, it was moved
to a patient it fitted, and the prose came with it. Fifty of those records in the training cohort
and five in eval still open with the name of the patient they were taken from. Mohamed Bangura's
intensive care admission reads "Abu was admitted to intensive care"; Zainab Nweke's reads "Ese was
admitted"; Hanna Alemayehu's asthma reviews are all three about Selamawit. The briefs quote the
summary, so each of them says it twice.

The patient is the subject of their own encounter summary, so the name at the front of it is theirs
by definition, and every other mention of that name in their record is the same person. Only the
author of the note is somebody else, and that is the one place the name is left alone.

One of the fifty-five was taken from a patient of the other sex -- Nnamdi Eze's palliative review
was written for Chidinma -- so a pronoun came with the name. There is exactly one, and it is named
here rather than found by a rule, because the only other feminine pronoun in his record is correct:
he is cared for by his sister and *her* two children, and a rule that read the record for its
patient's sex would take that away from her.

Usage:
    python src/sampling/let_the_record_name_the_patient_it_belongs_to.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}
EVERY_COHORT_FILE = ("patients.json", "patient_eval.json")

# A summary opens by naming whoever it is about.
WHO_IT_IS_ABOUT = re.compile(r"^([A-Z][a-zÀ-ſ']{2,})\b")
# The clinician who wrote the note is the one person in a record who is not the patient.
SOMEBODY_ELSE = "author_role"
# The pronouns that came with a name across a change of sex, read by hand. There are two, in one
# sentence of one record, and the only other feminine pronoun in it is correct: Nnamdi is cared for
# by his sister and *her* two children, which a rule reading the record for its patient's sex would
# take away from her.
A_PRONOUN_READ_BY_HAND = {"PT000738": (("She denies", "He denies"),
                                       ("that she can still swallow", "that he can still swallow"))}


def the_first_names_of(*patient_files: str) -> Set[str]:
    """Every first name the cohorts use, so a name can be told from an ordinary word.

    Args:
        patient_files: The patient files to read.

    Returns:
        The first names.
    """
    called = set()
    for patients_file in patient_files:
        for patient in json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8")):
            named = str(patient.get("name") or "").split()
            if named:
                called.add(named[0])
    return called


def the_donor_named_in(patient: Dict[str, Any], first_names: Set[str]) -> Optional[str]:
    """The name at the front of a patient's own summaries, where it is not their own.

    Args:
        patient: The patient.
        first_names: Every first name the cohorts use.

    Returns:
        The name the record was written for, or `None` where it is already theirs.
    """
    called = str(patient.get("name") or "").split()
    if not called:
        return None
    for entry in patient.get("expected_event_timeline") or []:
        opens = WHO_IT_IS_ABOUT.match(str(entry.get("encounter_summary") or "").strip())
        # A name the patient is already partly called is still their name: "Jean Bosco" opens the
        # summaries of a man whose name field reads "Jean Bosco Habimana".
        if opens and opens.group(1) in first_names and not a_name_of(patient, opens.group(1)):
            return opens.group(1)
    return None


def a_name_of(patient: Dict[str, Any], named: str) -> bool:
    """Whether a name is one the patient is called, in whole or in part.

    Args:
        patient: The patient.
        named: The name found at the front of a summary.

    Returns:
        Whether it is theirs.
    """
    called = str(patient.get("name") or "")
    return named == called.split()[0] or named in re.split(r"[\s-]+", called)


def every_string_about_the_patient(held: Any) -> Iterator[Tuple[Any, Any, str]]:
    """Every piece of prose in a record that is about its patient, with where it is held.

    The note's author is a person too, so their name is not walked into.

    Args:
        held: Any part of a record.

    Returns:
        Each (container, key, text) so the text can be written back.
    """
    if isinstance(held, dict):
        for key, value in held.items():
            if key == SOMEBODY_ELSE:
                continue
            if isinstance(value, str):
                yield held, key, value
            else:
                yield from every_string_about_the_patient(value)
    elif isinstance(held, list):
        for position, value in enumerate(held):
            if isinstance(value, str):
                yield held, position, value
            else:
                yield from every_string_about_the_patient(value)


def called_by_their_own_name(held: Any, was: str, instead: str, mrn: str) -> int:
    """Writes the patient's own name wherever their record used the donor's.

    Args:
        held: The record, changed in place.
        was: The donor's first name.
        instead: The patient's first name.
        mrn: Whose record it is, for the pronouns read by hand.

    Returns:
        How many pieces of prose changed.
    """
    # Never inside a longer name: a hyphen is a word boundary, so \bJean\b matches the Jean in
    # Jean-Pierre and every run would add another Pierre to him.
    naming = re.compile(rf"(?<![\w-]){re.escape(was)}(?![\w-])")
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = naming.sub(instead, written)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_pronouns_read_by_hand(held: Any, mrn: str) -> int:
    """Writes the pronouns a record kept from the patient it was taken from.

    Args:
        held: The record, changed in place.
        mrn: Whose record it is.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = written
        for was, instead in A_PRONOUN_READ_BY_HAND.get(mrn, ()):
            corrected = corrected.replace(was, instead)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]], record: Dict[str, Any],
            first_names: Set[str]) -> Dict[str, int]:
    """Give one record back its own patient's name, in place.

    Args:
        patient: The patient, corrected in place.
        encounters: Their visits, corrected in place.
        record: Their conversations, corrected in place.
        first_names: Every first name the cohorts use.

    Returns:
        How many records and pieces of prose were corrected.
    """
    mrn = patient["mrn_no"]
    everywhere = (patient, encounters, record)
    counted: Dict[str, int] = {}
    pronouns = sum(the_pronouns_read_by_hand(held, mrn) for held in everywhere)
    if pronouns:
        counted["pronouns that came with the name"] = pronouns
    donor = the_donor_named_in(patient, first_names)
    if not donor:
        return counted
    theirs = str(patient["name"]).split()[0]
    changed = sum(called_by_their_own_name(held, donor, theirs, mrn) for held in everywhere)
    if changed:
        counted["records given back their own patient's name"] = 1
        counted["  pieces of prose corrected"] = changed
    return counted


def _cohort(cohort: str, dry_run: bool, first_names: Set[str]) -> Dict[str, int]:
    """Give one cohort's records back their own patients' names."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for correction, how_many in settled(patient, emr.get(mrn) or [], seeds.get(mrn) or {},
                                            first_names).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        for path, held in ((patients_file, patients), (emr_file, emr), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let every record name the patient it belongs to."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    first_names = the_first_names_of(*EVERY_COHORT_FILE)
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run, first_names)
                      for cohort in COHORT_FILES}, indent=1))


if __name__ == "__main__":
    main()
