"""
Settles the labels a patient's age decides, and takes the acute events out of the chronic lists.

Four labels are not independent facts once an age is on the record, and `patient_biodata_coherence`
owns all four. They had drifted in twenty-eight records:

    a twenty-year-old mechanic filed with a marital status of "Not applicable (child)"
    a thirteen-year-old and a fourteen-year-old filed as university students, one reading nursing
    a five-year-old with primary education completed, and twelve-year-olds with secondary
    a seventy-five-year-old whose proxy introduces him as "their 81-year-old sibling"

The proxy's own words are the one of those four that no function owned, because the text is
hand-written and much better than any rule would write -- "Mother presenting concerns for her
6-year-old son, first time at this clinic" against the rule's "Parent presenting concerns for their
6-year-old son". So the text stays and only the age inside it is corrected.

Five chronic lists also held something that is not a chronic condition. An acute kidney injury
recorded as resolved is a past event; a hypertensive urgency is an episode of the hypertension
already on the list beside it; a laceration, a food poisoning and an abdominal-pain triage are
presenting complaints. Each leaves the chronic list and stays everywhere else it is written, so
the visit and the conversation about it are untouched and only the summary of the patient's
background changes. Three of the five are first-contact patients whose only listed condition this
was, and a healthy thirty-three-year-old with food poisoning genuinely carries no chronic disease.

A below-knee amputation after gangrene following a snakebite reads as acute and is not: the
snakebite is how it happened and the amputation is permanent. That is why these five are named
rather than matched.

One list runs short rather than long. PT000715 is recorded as carrying Alzheimer's disease and
Parkinson's disease, while his own admission note opens "a 73-year-old man with longstanding
hypertension, type 2 diabetes, dyslipidaemia and obesity", one of his labs is indicated for
"glycaemic control in the context of known type 2 diabetes mellitus", and one of his conversations
walks through a past visit about the diabetes. Four conditions his record documents throughout were
missing from the one field that summarises them.

Usage:
    python src/sampling/let_the_age_settle_the_labels_it_governs.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.patient_biodata_coherence import (
    MINOR_MAX_AGE,
    _NEEDS_TO_HAVE_LEFT_SCHOOL,
    coherent_education,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# How a proxy introduces the patient, so the age inside can be corrected without touching the
# hand-written words around it.
AN_AGE_IN_WORDS = re.compile(r"\d{1,3}(?=[\s‐-―-]year[\s‐-―-]old)")
# How far a proxy's rounding may differ from the record before it is naming someone else's age.
A_YEAR_EITHER_WAY = 1.0

AT_SCHOOL_STILL = "Secondary school student"
NOT_A_CHILD_ANY_MORE = "Single, never married"
FILED_AS_A_CHILD = "Not applicable"

# What sits on a chronic list and is not a chronic condition.
AN_EPISODE_NOT_A_BACKGROUND = {
    "PT000471": "Acute kidney injury, resolved",      # resolved, so a past event
    "PT000549": "Hypertensive urgency",               # an episode of the hypertension beside it
    "PT000637": "Laceration Wound",                   # a presenting complaint
    "PT000644": "Bacterial-toxin food poisoning",     # a presenting complaint
    "PT000665": "Acute abdominal pain triage",        # a presenting complaint
}


# What a record documents throughout and its chronic list leaves out.
WHAT_THE_NOTES_DOCUMENT = {
    "PT000715": ("Hypertension", "Type 2 Diabetes Mellitus", "Dyslipidemia", "Obesity"),
}


def the_age_in_words(said: str, age: float) -> str:
    """One piece of prose with every age in it put to the patient's own.

    Args:
        said: The prose, whose wording is otherwise kept exactly.
        age: The patient's age.

    Returns:
        The prose, naming the right age.
    """
    return AN_AGE_IN_WORDS.sub(str(int(round(age))), said)


def names_another_age(said: str, age: float) -> bool:
    """Whether a piece of prose introduces the patient as somebody of another age.

    Args:
        said: The prose.
        age: The patient's age.

    Returns:
        Whether an age in it is more than a year from theirs.
    """
    return any(abs(int(found) - age) > A_YEAR_EITHER_WAY
               for found in AN_AGE_IN_WORDS.findall(said))


def settled(patient: Dict[str, Any]) -> Dict[str, int]:
    """Put one patient's age-governed labels and chronic list right, in place.

    Args:
        patient: The patient, corrected in place.

    Returns:
        How many corrections were made, by correction.
    """
    counted: Dict[str, int] = {}

    def took(correction: str) -> None:
        counted[correction] = counted.get(correction, 0) + 1

    age = float(patient.get("age") or 0)
    sociocultural = patient.setdefault("sociocultural", {})
    occupation = str(patient.get("occupation") or "")
    if age <= MINOR_MAX_AGE and _NEEDS_TO_HAVE_LEFT_SCHOOL.search(occupation):
        patient["occupation"] = occupation = AT_SCHOOL_STILL
        took("work the age can hold")
    if age > MINOR_MAX_AGE and str(patient.get("marital_status") or "").startswith(FILED_AS_A_CHILD):
        patient["marital_status"] = NOT_A_CHILD_ANY_MORE
        took("a marital status the age can hold")
    education = coherent_education(age, occupation,
                                   str(sociocultural.get("education_level") or ""))
    if education != sociocultural.get("education_level"):
        sociocultural["education_level"] = education
        took("schooling the age can have finished")
    proxy = str(patient.get("proxy_details") or "")
    if proxy and names_another_age(proxy, age):
        patient["proxy_details"] = the_age_in_words(proxy, age)
        took("a proxy introducing them at their own age")
    mrn = str(patient.get("mrn_no") or "")
    episode = AN_EPISODE_NOT_A_BACKGROUND.get(mrn)
    carried = patient.get("medical_conditions") or []
    if episode and episode in carried:
        patient["medical_conditions"] = carried = [one for one in carried if one != episode]
        took("an episode taken off the chronic list")
    missing = [named for named in WHAT_THE_NOTES_DOCUMENT.get(mrn, ()) if named not in carried]
    if missing:
        patient["medical_conditions"] = carried + missing
        took("a condition the notes document put on the chronic list")
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort's age-governed labels."""
    patients_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
    return counted


def main() -> None:
    """Let the age settle every label it governs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
