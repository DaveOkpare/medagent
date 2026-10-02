"""
Gives the patient back their own pronoun.

Four patients have notes that call them by the other sex throughout a passage: a man's whole hospital
course written as "she was alert and oriented", "she was eating normally", "She was discharged in good
condition"; another man's review reading "She denies any calf pain" and "remains on her regular
anti-epileptic regimen".

Most apparent mismatches in this corpus are not mistakes. A child's history is given by the mother, so
"She denies fever" in a boy's note is the mother denying it, and a sentence that mixes the two -- "She
reports no recent changes to his medicines" -- has both people in it correctly. A passage is only
rewritten where the note names nobody else at all: no mother, no spouse, no adult child, nobody
accompanying, and no pronoun of the patient's own sex anywhere in the sentence. What is left is the
patient being called the wrong thing.

Usage:
    python src/sampling/settle_the_patient_pronoun.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

FEMALE = re.compile(r"\b(she|her|hers|herself)\b", re.I)
MALE = re.compile(r"\b(he|his|him|himself)\b", re.I)
# Anybody else the note could be speaking about or speaking through.
SOMEBODY_ELSE = re.compile(
    r"\b(?:mother|father|wife|husband|daughter|son|sister|brother|aunt|uncle|niece|nephew|grand\w+|"
    r"partner|carer|caregiver|guardian|parent|attendant|relative|neighbou?r|friend|adult child|"
    r"accompanied by|brought (?:in |to )?by|proxy|interpreter|teacher|nurse|midwife)\b", re.I)
# What each word becomes, read longest first so `hers` is not read as `her`.
AS_FEMALE = (("himself", "herself"), ("his", "her"), ("him", "her"), ("he", "she"))
AS_MALE = (("herself", "himself"), ("hers", "his"), ("her", "his"), ("she", "he"))
# The separators are captured so rebuilding the field restores its own line breaks: joining the
# sentences with a space instead rewrote every field in the corpus whether a pronoun moved or not.
SENTENCE = re.compile(r"((?<=[.;])\s)")


def _matching_case(word: str, instead: str) -> str:
    """The replacement carrying the capitalisation the word it replaces had."""
    return instead.capitalize() if word[:1].isupper() else instead


def _swapped(sentence: str, swaps: Any) -> str:
    """One sentence with every pronoun of one sex written as the other."""
    for word, instead in swaps:
        sentence = re.sub(rf"\b{word}\b",
                          lambda found: _matching_case(found.group(0), instead), sentence, flags=re.I)
    return sentence


def settled_for(written: str, sex: str) -> str:
    """One note field with any passage calling the patient the other sex put right.

    Args:
        written: The note field as written.
        sex: `M` or `F`, the sex the record gives the patient.

    Returns:
        The field, with only the sentences that name nobody else rewritten.
    """
    wrong, right = (FEMALE, MALE) if sex == "M" else (MALE, FEMALE)
    swaps = AS_MALE if sex == "M" else AS_FEMALE
    settled = []
    for part in SENTENCE.split(written):
        alone = (wrong.search(part) and not right.search(part) and not SOMEBODY_ELSE.search(part))
        settled.append(_swapped(part, swaps) if alone else part)
    return "".join(settled)


def settle(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> int:
    """Put every passage of one patient's notes into their own pronoun, in place.

    Args:
        patient: The patient, read for the sex the record gives them.
        events: The patient's encounters, corrected in place.

    Returns:
        How many note fields changed.
    """
    sex = str(patient.get("sex") or "").upper()[:1]
    if sex not in ("M", "F"):
        return 0
    settled = 0
    for event in events:
        note = (event.get("note") or {}).get("note") or {}
        if SOMEBODY_ELSE.search(json.dumps(note, ensure_ascii=False)):
            continue
        for field, written in note.items():
            if not isinstance(written, str):
                continue
            instead = settled_for(written, sex)
            if instead != written:
                note[field] = instead
                settled += 1
    return settled


def settle_cohort(cohort: str, dry_run: bool) -> Counter:
    """Put every such passage in one cohort right.

    Args:
        cohort: `train` or `eval`.
        dry_run: When set, report without writing.

    Returns:
        Counts of fields settled, by patient.
    """
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    for patient in patients:
        settled = settle(patient, emr.get(patient["mrn_no"]) or [])
        if settled:
            tally[patient["mrn_no"]] = settled
    if not dry_run:
        write(DATA_DIR / emr_file, emr)
    return tally


def main() -> None:
    """Gives the patient back their own pronoun."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = settle_cohort(cohort, arguments.dry_run)
        print(f"{cohort}: {sum(tally.values())} note fields settled across {len(tally)} patients")
        for mrn, count in sorted(tally.items()):
            print(f"  {mrn}  {count}")


if __name__ == "__main__":
    main()
