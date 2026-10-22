"""Stop an adult's record calling the patient a child.

Fifty-five passages across twenty-six adult records describe the patient as "the child" or "the
infant": a sixty-year-old who "became alert, fed well and was able to sit with support", a
thirty-six-year-old whose "vitals were within normal paediatric limits". Seventeen more call them a
boy or a girl outright -- "Severe perforated appendicitis in a 58-year-old boy", "Dikeledi Mahao, a
75-year-old girl, was carried into the district hospital by her mother". It is the same template
leak that put a toddler's whole admission on a woman of seventy-nine.

Two rules run over every adult. The noun is corrected wherever it appears, because a figure beside
it settles the question: nobody is a fifty-eight-year-old boy. "The child" is corrected only in the
fields that narrate the admission -- the hospital course, the daily notes, the discharge condition,
the observations and the reason -- because a `subjective` field is where a proxy speaks, and there
"the child reports that Etienne ingested bleach" is the adult son who brought him in.

Those same records also have a parent bringing the patient in, reporting the history and being
counselled, while their own header says "Patient querying for self" with no proxy at all. That is
read by hand in `let_each_named_record_say_one_thing`, because taking the parent out of "was brought
by his mother who reports a first witnessed seizure" leaves "was brought who reports", and every
one of those sentences is built differently. Elsewhere a parent attending an adult is left alone: a
twenty-three-year-old with cerebral palsy really does have parents who report for him.

Usage:
    python src/sampling/let_the_narrative_describe_the_body_it_is_about.py [--dry-run]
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
COHORT_FILES = {"main": ("patients.json", "emr.json"), "eval": ("patient_eval.json", "emr_eval.json")}

AN_ADULT_IS = 18.0
# The fields that narrate the admission itself, where nobody but the clinician is speaking.
IT_NARRATES_THE_ADMISSION = ("hospital_course_narrative", "daily_notes", "discharge_condition",
                             "observations", "reason")
# What the narrative calls the patient, and what it should call them.
AS_THE_PATIENT_IS_CALLED: Tuple[Tuple[str, str], ...] = (
    ("The child", "The patient"), ("the child", "the patient"),
    ("The infant", "The patient"), ("the infant", "the patient"),
    ("The toddler", "The patient"), ("the toddler", "the patient"),
)
# The patient's own age beside a childhood noun, which no adult carries, and the noun an adult
# takes instead. The figure is kept exactly as the note wrote it.
A_CHILDHOOD_NOUN = re.compile(r"(\d+[\s\u2011-]*year[\s\u2011-]*old\s+)(boy|girl)\b",
                              re.IGNORECASE)
AS_AN_ADULT_IS_CALLED = {"M": "man", "F": "woman"}

# Somebody else's child, which the possessive marks and which is not the patient.
IT_IS_SOMEBODY_ELSES = re.compile(r"\b(?:her|his|their|its|the patient's|a|an|adult|one)\s*$",
                                  re.IGNORECASE)
HOW_FAR_BACK_A_POSSESSIVE_REACHES = 12
# "The child" is the opening of "the children", which is a different word and somebody else's.
A_LONGER_WORD = re.compile(r"^[A-Za-z]")


def the_patient_named(written: str) -> str:
    """One narrative with every mention of a child replaced by the patient.

    Args:
        written: The field.

    Returns:
        The field, with a possessive mention left alone.
    """
    for was, instead in AS_THE_PATIENT_IS_CALLED:
        settled = []
        at = 0
        while True:
            found = written.find(was, at)
            if found == -1:
                settled.append(written[at:])
                break
            lead = written[max(0, found - HOW_FAR_BACK_A_POSSESSIVE_REACHES):found]
            trails = written[found + len(was):]
            settled.append(written[at:found])
            kept = IT_IS_SOMEBODY_ELSES.search(lead) or A_LONGER_WORD.match(trails)
            settled.append(was if kept else instead)
            at = found + len(was)
        written = "".join(settled)
    return written


def the_adult_noun_used(written: str, sex: str) -> str:
    """One field with a childhood noun beside an adult's own age corrected.

    Args:
        written: The field.
        sex: The patient's sex, which picks the noun.

    Returns:
        The field.
    """
    instead = AS_AN_ADULT_IS_CALLED.get(sex, "adult")
    return A_CHILDHOOD_NOUN.sub(lambda found: found.group(1) + instead, written)


def the_record_settled(patient: Dict[str, Any], encounters: Any) -> int:
    """Describe one adult's record as an adult's, in place.

    Args:
        patient: The patient, read for their age and sex.
        encounters: Their visits, corrected in place.

    Returns:
        How many fields changed.
    """
    if float(patient.get("age") or 0) < AN_ADULT_IS:
        return 0
    sex = str(patient.get("sex") or "")
    changed = 0
    for encounter in encounters:
        body = (encounter.get("note") or {}).get("note") or {}
        for field, written in list(body.items()):
            if not isinstance(written, str):
                continue
            settled = the_adult_noun_used(written, sex)
            if field in IT_NARRATES_THE_ADMISSION:
                settled = the_patient_named(settled)
            if settled != written:
                body[field] = settled
                changed += 1
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's narratives."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed = sum(the_record_settled(patient, emr.get(patient["mrn_no"]) or [])
                  for patient in patients)
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"a passage that described an adult as a child": changed} if changed else {}


def main() -> None:
    """Let the narrative describe the body it is about."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
