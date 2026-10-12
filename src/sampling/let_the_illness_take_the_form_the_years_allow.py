"""
Names the form of an illness a patient's age allows, where the record names one it does not.

A review listed six presentations as impossible for the age they are recorded at. Four are not.

A childhood-onset fluency disorder in a forty-seven-year-old is not a contradiction: that is the
name of the condition, a stammer that began in childhood and never left, and thirteen adults here
carry it correctly. Age-related cataract at forty-two and forty-six reads early against a European
textbook and not against these countries, where lens opacity arrives a decade or more sooner on
ultraviolet exposure and poor nutrition. Hypertension on two maximum-dose drugs at twenty-two does
not occur in this corpus at all -- no patient under thirty-five is on two antihypertensives at
their ceiling. And migraine in the old, which the review read as a new headache carelessly
labelled, is in every one of the nine records documented against the criteria and against the red
flags: each note names temporal arteritis, subarachnoid haemorrhage, an intracranial mass and
medication overuse, and excludes them.

Three are real, and each turned out to carry a second fault inside it.

PT000429 is eighty-two and coded for a primary spontaneous pneumothorax. Primary means there is no
lung disease behind it, which is why it is a disease of tall people in their twenties; at
eighty-two the air escaped through emphysematous lung that nobody had yet looked for. Her note
denies a history of lung disease, which is consistent -- subclinical emphysema is undiagnosed by
definition -- so the diagnosis becomes secondary and the assessment says what it escaped through.

PT000088 is ninety-one and coded for a first episode of genital herpes. The morphology her note
describes is right for a primary infection, but a primary infection at ninety-one needs a new
exposure, and the far likelier thing in a ninety-one-year-old is a latent infection reactivating
for the first time in a way anybody noticed. So it becomes a first recognised episode, and the
assessment says which of the two it is.

EV000160 has cerebral malaria twice, at eighty-six and again at eighty-seven and a half. Cerebral
malaria kills a fifth of the people who get it, and he is an elderly man with COPD. His second
admission also records a blood glucose of 2.4 and a status epilepticus, either of which accounts
for the coma on its own -- and he has epilepsy, on treatment, which his own note that night denies
he has any history of. So the second episode is named severe malaria with hypoglycaemia, the coma
is attributed to what measured low, and the note stops contradicting his problem list.

Usage:
    python src/sampling/let_the_illness_take_the_form_the_years_allow.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.the_plan_beside_each_visit import the_planned_event

# The corpus writes a narrow no-break space between a figure and what it measures, and a
# no-break space inside a phrase like "type 2 diabetes". A sentence quoted here with ordinary
# spaces would match neither, and a pattern that matches nothing is a correction that never
# happens -- so every run of whitespace in a quoted sentence matches any run of whitespace.
THIN = "\u202f"
ANY_WHITESPACE = re.compile(r"\s+")


def as_written_anywhere(sentence: str) -> re.Pattern:
    """One quoted sentence, matching however its whitespace is typed.

    Args:
        sentence: The sentence as it is quoted here.

    Returns:
        A pattern matching it with any kind of space between its words.
    """
    return re.compile(r"\s+".join(re.escape(word) for word in ANY_WHITESPACE.split(sentence)))

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class TheFormItTakes(NamedTuple):
    """The form of an illness the patient's years allow, and how the note must follow.

    Attributes:
        was: The diagnosis as the record names it.
        instead: The form the patient's age allows.
        code: The code that form takes, or `None` to keep the one it has.
        in_the_note: What each passage of the note should say instead.
    """

    was: str
    instead: str
    code: Optional[str]
    in_the_note: Tuple[Tuple[str, str], ...]


THE_FORM_THE_YEARS_ALLOW: Dict[Tuple[str, int], TheFormItTakes] = {
    ("PT000429", 10): TheFormItTakes(
        "Primary spontaneous pneumothorax", "Secondary spontaneous pneumothorax", None,
        (("The clinical picture is most consistent with a primary spontaneous pneumothorax of "
          "moderate size in a patient with known hypertension and type 2 diabetes mellitus.",
          "The clinical picture is most consistent with a secondary spontaneous pneumothorax of "
          "moderate size. At eighty-two a spontaneous pneumothorax is not primary: the air "
          "escapes through emphysematous lung, which she has not been investigated for and would "
          "not know she had. Her hypertension and type 2 diabetes mellitus are stable."),),),
    ("PT000088", 11): TheFormItTakes(
        "Genital herpes simplex infection, first episode",
        "Genital herpes simplex infection, first recognised episode", None,
        (("This presentation is consistent with a first episode of genital herpes simplex "
          "infection of moderate severity, occurring against a background of chronic "
          "hypothyroidism, hypertension. The pattern of grouped painful ulcers and inguinal "
          "lymphadenopathy is typical for primary herpes.",
          "This presentation is consistent with genital herpes simplex infection of moderate "
          "severity, occurring against a background of chronic hypothyroidism and hypertension. "
          "The pattern of grouped painful ulcers and inguinal lymphadenopathy is the pattern of a "
          "primary infection, but at ninety-one a primary infection would require a new exposure; "
          "the likelier account is a latent infection reactivating severely for the first time "
          "anybody has noticed, which is what immunosenescence does."),),),
    ("EV000160", 6): TheFormItTakes(
        "Cerebral Malaria (Plasmodium falciparum with cerebral involvement)",
        "Severe falciparum malaria with hypoglycaemia", "B50.8",
        (("No prior seizure history.",
          "He has epilepsy and takes his medication; his son reports no change to it."),
         (f"1. Cerebral malaria (Plasmodium falciparum) presenting with severe encephalopathy "
          f"(GCS{THIN}6) and seizures.",
          f"1. Severe falciparum malaria with hypoglycaemia. The encephalopathy (GCS{THIN}6) is "
          "accounted for by a blood glucose of 2.4 mmol/L and by a status epilepticus in a "
          f"man with established epilepsy, so cerebral malaria is not invoked for it; he survived "
          f"cerebral malaria eighteen months ago and a second episode at eighty-seven is not what "
          f"the mortality of that illness allows."),),),
}


def named_for_its_form(mrn: str, encounter: Dict[str, Any],
                       timeline: Any) -> Counter:
    """Names one visit's illness the form the patient's years allow.

    Args:
        mrn: The patient's record number.
        encounter: The visit, changed in place.
        timeline: The patient's planned timeline, changed in place.

    Returns:
        What changed.
    """
    metadata = encounter.get("metadata") or {}
    event = int(metadata.get("event_index") or 0)
    form = THE_FORM_THE_YEARS_ALLOW.get((mrn, event))
    if form is None:
        return Counter()
    changed: Counter = Counter()
    for diagnosis in metadata.get("diagnoses") or []:
        if str(diagnosis.get("name") or "") != form.was:
            continue
        diagnosis["name"] = form.instead
        if form.code is not None:
            diagnosis["icd10_code"] = form.code
        changed[f"{form.was} -> {form.instead}"] += 1
    planned = the_planned_event(timeline, event)
    for holder in ((encounter.get("note") or {}).get("note") or {}, planned or {}):
        for field, written in list(holder.items()):
            if not isinstance(written, str):
                continue
            corrected = written
            for was, instead in ((form.was, form.instead),) + form.in_the_note:
                corrected = as_written_anywhere(was).sub(
                    lambda _found, instead=instead: instead, corrected)
            if corrected != written:
                holder[field] = corrected
                changed["the note followed the diagnosis"] += 1
    return changed


def renamed_for(patient: Dict[str, Any], encounters: Any) -> Counter:
    """Names each of one patient's illnesses the form their years allow.

    Args:
        patient: The patient, whose plan is changed in place.
        encounters: The patient's visits, changed in place.

    Returns:
        What changed.
    """
    changed: Counter = Counter()
    mrn = str(patient.get("mrn_no") or "")
    for encounter in encounters or []:
        changed.update(named_for_its_form(mrn, encounter,
                                          patient.get("expected_event_timeline")))
    return changed


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Names each of one cohort's illnesses the form its patients' years allow.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    changed: Counter = Counter()
    for patient in patients:
        changed.update(renamed_for(patient, emr.get(patient["mrn_no"])))
    if changed and not dry_run:
        write(DATA_DIR / emr_file, emr)
        write(DATA_DIR / patient_file, patients)
    return dict(changed)


def main() -> None:
    """Let every illness take the form the patient's years allow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
