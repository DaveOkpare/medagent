"""
Codes every diagnosis in the classification the country coding it actually uses.

ICD-10 comes in two forms. The WHO publishes the international one, four characters at most: a
letter, two digits, and sometimes a point and one digit. The United States publishes a clinical
modification of it, which subdivides those rubrics to five, six and seven characters and adds a
seventh character to injuries saying whether the visit is the first for it, a later one, or a
sequela. Every country in this corpus -- Nigeria, Ghana, Kenya, Rwanda, Uganda, Tanzania, Benin,
Cameroon, Morocco -- codes in the WHO classification. None of them codes in the American one.

Two thousand three hundred and eighty-nine coded diagnoses were in the American form: `G40.909`
for epilepsy, `E11.42` for diabetic neuropathy, `S72.309A` for a femoral shaft fracture. Seven
hundred and eight of them are also quoted in the prose of the note that holds them, so the coding
and the writing move together or the record stops agreeing with itself.

The American code's first four characters are the WHO rubric it subdivides, because that is how the
modification was built, so almost all of this is dropping what the WHO classification does not
have. Three departures from that:

Some categories the WHO does not subdivide at all -- `F03` unspecified dementia, `R53` malaise and
fatigue, `W19` unspecified fall -- so the fourth character goes too.

Some American rubrics have no WHO counterpart. `I50.2` systolic heart failure, `G89.2` chronic
pain, `R65.21` septic shock, `T79.A2` traumatic compartment syndrome and the `J45.3`-`J45.5`
asthma severities are all the modification's own; each goes to the WHO code for what the diagnosis
says -- `I50.0`, `R52.2`, `R57.2`, `T79.6`, `J45.9` or `J46`.

And some would assert what the diagnosis denies. `S51` is the forearm and four of these name the
hand. `H40.2` is angle-closure glaucoma and the diagnosis says open-angle. `T63.0` is snake venom
and the diagnosis says rodenticide. `M80.0` is postmenopausal osteoporosis and six of the seven
patients holding it are men, so theirs becomes `M80.8`. The two sequela codes become the WHO
sequela codes they mean, `T90.5` for a head injury's late effects and `T91.3` for a cord injury's.

Usage:
    python src/sampling/let_the_code_belong_to_the_classification_in_use.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}
# A code in the WHO classification: a letter, two digits, and at most one digit after a point.
IN_THE_WHO_CLASSIFICATION = re.compile(r"^[A-Z]\d{2}(?:\.\d)?$")
# Categories the WHO classification leaves whole, where the American one adds a fourth character.
NOT_SUBDIVIDED = frozenset({"B73", "F03", "H71", "R53", "T16", "W19"})
# Where the rubric the American code subdivides is the modification's own, or where keeping it would
# assert what the diagnosis denies. The comment on each line is the WHO code's own title.
ELSEWHERE_IN_THE_WHO_CLASSIFICATION: Dict[str, str] = {
    "F10.23": "F10.3",     # alcohol withdrawal state
    "F10.231": "F10.4",    # alcohol withdrawal state with delirium
    "F11.21": "F11.3",     # opioid withdrawal state
    "F20.81": "F20.9",     # schizophrenia, unspecified -- the diagnosis is an exacerbation of it
    "F80.81": "F98.5",     # stuttering (stammering)
    "G40.901": "G41.9",    # status epilepticus, unspecified
    "G89.29": "R52.2",     # other chronic pain
    "H10.13": "H10.3",     # acute conjunctivitis, unspecified
    "H40.22": "H40.1",     # primary open-angle glaucoma -- H40.2 is the angle-closure kind
    "I50.21": "I50.1",     # left ventricular failure -- the diagnosis names pulmonary oedema
    "I50.22": "I50.0",     # congestive heart failure
    "I50.23": "I50.0",     # congestive heart failure
    "I85.11": "I85.0",     # oesophageal varices with bleeding
    "J12.82": "U07.1",     # COVID-19, virus identified
    "J45.30": "J45.9",     # asthma, unspecified
    "J45.40": "J45.9",     # asthma, unspecified
    "J45.51": "J46",       # status asthmaticus
    "J45.902": "J46",      # status asthmaticus
    "L02.619": "L02.4",    # cutaneous abscess, furuncle and carbuncle of limb
    "L89.152": "L89.1",    # decubitus ulcer, stage II
    "L89.159": "L89.9",    # decubitus ulcer, stage unspecified
    "L89.32": "L89.1",     # decubitus ulcer, stage II
    "M62.830": "M62.6",    # muscle strain
    "M62.84": "M62.5",     # muscle wasting and atrophy, not elsewhere classified
    "R65.21": "R57.2",     # septic shock
    "S06.9X9A": "S06.5",   # traumatic subdural haemorrhage -- the diagnosis names one
    "S06.9X9S": "T90.5",   # sequelae of intracranial injury
    "S22.3XXA": "S22.4",   # multiple fractures of ribs
    "S31.609A": "S31.1",   # open wound of abdominal wall
    "S34.109S": "T91.3",   # sequelae of injury of spinal cord
    "S40.81": "S40.0",     # contusion of shoulder and upper arm
    "S51.90": "S61.9",     # open wound of wrist and hand -- S51 is the forearm
    "S51.809A": "S61.8",   # open wound of other parts of wrist and hand
    "S51.909A": "S61.9",   # open wound of wrist and hand, part unspecified
    "S61.009A": "S61.9",   # open wound of wrist and hand -- S61.0 is the finger
    "S61.10": "S61.9",     # open wound of wrist and hand, part unspecified
    "S71.311A": "S81.0",   # open wound of knee -- S71 is the hip and thigh
    "S78.12": "S88.1",     # traumatic amputation between knee and ankle
    "S81.001A": "S81.8",   # open wound of other parts of lower leg -- S81.0 is the knee
    "S81.30": "S81.8",     # open wound of other parts of lower leg
    "S81.32": "S81.8",     # open wound of other parts of lower leg
    "T45.1X5A": "T60.4",   # toxic effect of rodenticides
    "T63.0X1A": "T60.4",   # toxic effect of rodenticides -- T63.0 is snake venom
    "T63.4X5A": "T62.0",   # toxic effect of ingested mushrooms
    "T79.A11A": "T79.6",   # traumatic ischaemia of muscle
    "T79.A21A": "T79.6",   # traumatic ischaemia of muscle
}
# Osteoporosis with a pathological fracture is filed by what caused the osteoporosis, and M80.0 says
# the menopause did. M80.8 is the code for every other cause.
OSTEOPOROSIS_WITH_A_FRACTURE = re.compile(r"^M80\.")
AFTER_THE_MENOPAUSE = "M80.0"
OSTEOPOROSIS_OTHERWISE_CAUSED = "M80.8"
# No woman reaches the menopause before this, so below it the fracture has another cause.
THE_MENOPAUSE_BY_AGE = 50.0


def as_who_coding(code: str, sex: str, age: Optional[float]) -> str:
    """One diagnosis code in the WHO classification.

    Args:
        code: The code as the record holds it.
        sex: The patient's sex, which decides whether osteoporosis is the menopause's.
        age: The patient's age in years, for the same reason.

    Returns:
        The WHO code, or `code` unchanged if it is already one.
    """
    if IN_THE_WHO_CLASSIFICATION.match(code):
        return code
    if OSTEOPOROSIS_WITH_A_FRACTURE.match(code):
        after_the_menopause = sex.upper().startswith("F") and (age or 0.0) >= THE_MENOPAUSE_BY_AGE
        return AFTER_THE_MENOPAUSE if after_the_menopause else OSTEOPOROSIS_OTHERWISE_CAUSED
    if code in ELSEWHERE_IN_THE_WHO_CLASSIFICATION:
        return ELSEWHERE_IN_THE_WHO_CLASSIFICATION[code]
    category = code[:3]
    if category in NOT_SUBDIVIDED:
        return category
    return code[:5] if len(code) > 4 and code[3] == "." else category


def _recoded(written: str, by_code: Dict[str, str]) -> str:
    """One passage of prose with every code in it put into the WHO classification.

    Longer codes are substituted first, so `H40.1130` is not left as `H40.11` plus a stray `30`.

    Args:
        written: The passage.
        by_code: What each code becomes.

    Returns:
        The passage, recoded.
    """
    for code in sorted(by_code, key=len, reverse=True):
        if code in written:
            written = re.sub(re.escape(code) + r"(?![\dA-Za-z.])", by_code[code], written)
    return written


def _in_the_note(encounter: Dict[str, Any], by_code: Dict[str, str]) -> int:
    """Puts the codes a note quotes into the WHO classification.

    Args:
        encounter: One visit.
        by_code: What each code becomes.

    Returns:
        How many of the note's fields changed.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        recoded = _recoded(written, by_code)
        if recoded != written:
            note[field] = recoded
            changed += 1
    return changed


def recoded_for(encounters: Any, sex: str, age: Optional[float]) -> Tuple[int, int, Counter]:
    """Puts one patient's whole record into the WHO classification.

    Args:
        encounters: The patient's visits, changed in place.
        sex: The patient's sex.
        age: The patient's age in years.

    Returns:
        How many codes changed, how many note fields changed, and what became what.
    """
    codes = fields = 0
    became: Counter = Counter()
    for encounter in encounters or []:
        by_code: Dict[str, str] = {}
        for diagnosis in (encounter.get("metadata") or {}).get("diagnoses") or []:
            code = str(diagnosis.get("icd10_code") or "")
            if not code:
                continue
            who = as_who_coding(code, sex, age)
            if who != code:
                diagnosis["icd10_code"] = who
                by_code[code] = who
                became[f"{code} -> {who}"] += 1
                codes += 1
        if by_code:
            fields += _in_the_note(encounter, by_code)
    return codes, fields, became


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Puts one cohort's coding into the WHO classification.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    patient_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    codes = fields = patients_touched = 0
    became: Counter = Counter()
    for patient in patients:
        changed_codes, changed_fields, what = recoded_for(
            emr.get(patient["mrn_no"]), str(patient.get("sex") or ""),
            patient.get("age") and float(patient["age"]))
        codes += changed_codes
        fields += changed_fields
        became.update(what)
        patients_touched += 1 if changed_codes else 0
    if codes and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"patients": patients_touched, "codes": codes, "note_fields": fields,
            "distinct": len(became), "most_common": became.most_common(8)}


def main() -> None:
    """Code every diagnosis in the classification the country coding it uses."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
