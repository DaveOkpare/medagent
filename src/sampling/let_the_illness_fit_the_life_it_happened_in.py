"""
Gives one record's pancreatitis a cause its patient could have, and its tuberculosis a first day.

PT000389 is a Hausa woman whose record states her religion as Sunni Islam. Her pancreatitis of
nineteen months ago is attributed to drink in four places: "She attributes the onset to heavy
alcohol consumption earlier today", "likely alcohol-related", "Alcohol cessation counselling and
referral to addiction support services", and the planned summary's "after heavy alcohol intake".
Her own ultrasound that day reports "Bulky oedematous pancreas, no gallstones", so the two
commonest causes are the one her faith makes unlikely and the one her imaging excludes.

The cause her record already holds is her lupus. Acute pancreatitis is a recognised manifestation
of systemic lupus erythematosus, she has carried the diagnosis for five years, and a flare is what
a pancreatitis with no stones and no alcohol in a thirty-three-year-old is. So the visit reads as
the presenting feature of a flare, with a fortnight of arthralgia and malar rash before it and
corticosteroid in the plan instead of addiction services. Two other things on the same note go
with it: a "History of breast cancer -- in remission" that belongs to no condition in her record,
and a denial of "similar previous episodes aside from the admission 1.6 years ago", which is the
admission being written.

Her tuberculosis has the opposite problem: it is only ever on treatment. The clinic review at
twelve months says she is "five months into therapy", which puts the start at seventeen months,
where she has no visit at all -- and the planned summary of that same review says it is the
"transition to continuation phase rifampicin/isoniazid for 4 months" with the "next sputum at
month 5", which is the two-month mark, not the fifth. Two months before it she spent five nights
in intensive care with Escherichia coli urosepsis. That admission is where the tuberculosis is
found, as it often is in a high-burden setting -- a chest film taken for the breathlessness she
arrived with, a right upper-zone cavity, a positive sputum Xpert, and the intensive phase started
before she went home, which is also what the right apical crackles at the later review are.

Usage:
    python src/sampling/let_the_illness_fit_the_life_it_happened_in.py [--dry-run]
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_an_illness_had_once_be_had_once import said_everywhere
from sampling.let_the_record_name_the_patient_it_belongs_to import every_string_about_the_patient

DATA_DIR = ROOT / "data"
EMR_FILE = "emr.json"
PATIENTS_FILE = "patients.json"
SEED_FILE = "session_seeds.json"
WHOSE_RECORD = "PT000389"

_GAP = r"[\s  ]*"
_SPACE = r"[\s  ]+"

THE_PANCREATITIS = 14
THE_ADMISSION_THAT_FOUND_IT = 17
THE_REVIEW_ON_TREATMENT = 19

# The pancreatitis, read as what a woman who does not drink and has no stones gets.
AS_THE_PANCREATITIS_READS: Tuple[Tuple[str, str], ...] = (
    (rf"reports a recurrence of severe, constant epigastric pain",
     "reports severe, constant epigastric pain"),
    (rf"She attributes the onset to heavy alcohol consumption earlier today\.{_GAP}She denies "
     rf"fever, jaundice, or similar previous episodes aside from the admission 1\.6{_SPACE}years "
     rf"ago\.",
     "She has had no pain like it before. For the past fortnight her hands and knees have ached "
     "in the mornings and a rash has come up across her cheeks and the bridge of her nose, which "
     "she put down to the heat. She does not drink alcohol."),
    (rf"Acute pancreatitis, moderate severity \(lipase >20× ULN, CRP 98{_GAP}mg/L, no organ "
     rf"failure\) – likely alcohol{_GAP}[‐-―-]?{_GAP}related\.",
     "Acute pancreatitis, moderate severity (lipase >20× ULN, CRP 98 mg/L, no organ "
     "failure). The ultrasound shows no gallstones and she does not drink, which leaves her "
     "lupus: pancreatitis is a recognised manifestation of it, and the fortnight of arthralgia "
     "and malar rash before this says she is in flare."),
    (rf"4\.{_GAP}Systemic lupus erythematosus – stable, no current flare\.{_GAP}"
     rf"5\.{_GAP}History of breast cancer – in remission\.",
     "4. Systemic lupus erythematosus – acute flare, of which this pancreatitis is the "
     "presenting feature."),
    (rf"7\.{_GAP}Alcohol cessation counselling and referral to addiction support services\.",
     "7. Intravenous methylprednisolone 1 mg/kg daily for the lupus flare, stepping down to oral "
     "prednisone on discharge, with rheumatology review before she goes home."),
)
# The steroid the flare is treated with, written the way her other orders are.
AS_THE_FLARE_IS_TREATED = {"drug_name": "methylprednisolone", "dosage": 70.0, "dosage_unit": "mg",
                           "route": "intravenous", "frequency": "once daily", "duration": "3 days",
                           "adherence_status_verified": True}
# Its planned summary, which says the same thing in the patient's own timeline.
AS_THE_SUMMARY_READS: Tuple[Tuple[str, str], ...] = (
    ("for about 6 hours, after heavy alcohol intake.",
     "for about 6 hours, on a fortnight of aching hands and a malar rash."),
    ("admitted for IV Ringer's lactate, opioid analgesia, early oral refeeding as tolerated, "
     "alcohol cessation counselling.",
     "admitted for IV Ringer's lactate, opioid analgesia, early oral refeeding as tolerated, and "
     "intravenous methylprednisolone for the lupus flare it presented."),
    ("Diagnosed with Septic shock; sepsis bundle within the first hour:",
     "Diagnosed with Septic shock, and with pulmonary tuberculosis found on a chest film taken on "
     "day 4 for breathlessness that had not settled with the sepsis; sepsis bundle within the "
     "first hour:"),
    ("a scheduled TB clinic review, now 5 months into treatment,",
     "a scheduled TB clinic review, now 2 months into treatment and switching to the "
     "continuation phase,"),
)

# The admission the tuberculosis is found on, which is already five nights long and already has a
# breathlessness to film.
AS_THE_ADMISSION_FOUND_IT: Tuple[Tuple[str, str], ...] = (
    # Appended to the day-4 entry rather than given a heading of its own, so the stay keeps one
    # entry per day.
    (rf"creatinine further fell to 558{_GAP}\u00b5mol/L and potassium normalised\.",
     "creatinine further fell to 558 \u00b5mol/L and potassium normalised. The breathlessness she "
     "arrived with had not settled as the sepsis did, so a chest film was taken: a thick-walled "
     "cavity in the right upper zone with surrounding infiltrate. Sputum Xpert MTB/RIF returned "
     "positive with no rifampicin resistance, and a four-drug intensive phase of rifampicin, "
     "isoniazid, pyrazinamide and ethambutol was started the same evening with pyridoxine cover; "
     "on being asked again, she said she had been coughing for weeks before this admission and "
     "had lost weight she had put down to her lupus."),
    (rf"Prompt source control with antibiotics and fluid resuscitation resulted in rapid "
     rf"haemodynamic recovery and renal function improvement\.",
     "Prompt source control with antibiotics and fluid resuscitation resulted in rapid "
     "haemodynamic recovery and renal function improvement. A chest film taken on day 4 for "
     "persisting breathlessness found a right upper-zone cavity, and a positive sputum Xpert "
     "MTB/RIF makes this a second, unrelated diagnosis: pulmonary tuberculosis, for which the "
     "intensive phase was started before discharge and which she will follow up at the TB "
     "clinic."),
)
A_SECOND_DIAGNOSIS = {"name": "Pulmonary tuberculosis, newly diagnosed", "icd10_code": "A15.0"}
AS_THE_INTENSIVE_PHASE_IS_ORDERED = (
    {"drug_name": "rifampicin/isoniazid/pyrazinamide/ethambutol", "dosage": 4.0,
     "dosage_unit": "tablet", "route": "oral", "frequency": "once daily", "duration": "2 months",
     "adherence_status_verified": True},
    {"drug_name": "pyridoxine", "dosage": 25.0, "dosage_unit": "mg", "route": "oral",
     "frequency": "once daily", "duration": "6 months", "adherence_status_verified": True},
)
WHAT_THE_FILM_SHOWED = {
    "modality": "Digital Radiography (X-Ray)", "anatomical_site": "Chest", "view": "AP supine",
    "indication": "Persisting breathlessness on day 4 of an admission for urosepsis",
    "description": "Thick-walled cavity in the right upper zone with surrounding reticulonodular "
                   "infiltrate; no pleural effusion, heart size normal.",
    "clinical_impression": "Cavitating right upper-zone disease, consistent with pulmonary "
                           "tuberculosis.",
}

# The review two months in, which calls itself the fifth.
AS_THE_REVIEW_READS: Tuple[Tuple[str, str], ...] = (
    (rf"attends her scheduled TB clinic review, now five months into therapy\.",
     "attends her scheduled TB clinic review at the end of the intensive phase, two months into "
     "therapy."),
    (rf"Weight 66\.7\.0{_GAP}kg", "Weight 66.7 kg"),
    (rf"Repeat sputum smear microscopy for AFB now \(month 5\) and at the end of the continuation "
     rf"phase to confirm sustained conversion\.",
     "Repeat sputum smear microscopy for AFB now (month 2), again at month 5, and at the end of "
     "the continuation phase to confirm sustained conversion."),
    (rf"Continue rifampicin/isoniazid 600{_GAP}mg PO once daily for the remaining four"
     rf"{_GAP}[‐-―-]?{_GAP}month continuation phase\.",
     "Step down from the four-drug intensive phase to rifampicin/isoniazid 600 mg PO once daily "
     "for the four-month continuation phase."),
)


def the_prose_settled(held: Any, readings: Tuple[Tuple[str, str], ...]) -> int:
    """Apply one set of readings to every piece of prose in a record, in place.

    A reading whose replacement already stands is skipped, because several of them keep the line
    they extend and would otherwise extend it again on every run.

    Args:
        held: Any part of the record, corrected in place.
        readings: Pattern and replacement pairs.

    Returns:
        How many pieces of prose changed.
    """
    changed = 0
    for container, key, written in list(every_string_about_the_patient(held)):
        corrected = written
        for pattern, instead in readings:
            if instead in corrected:
                continue
            corrected = re.sub(pattern, instead, corrected)
        if corrected != written:
            container[key] = corrected
            changed += 1
    return changed


def the_order_added(encounter: Dict[str, Any], orders: Tuple[Dict[str, Any], ...]) -> int:
    """Add orders a visit should carry and does not, in place.

    Args:
        encounter: The visit, corrected in place.
        orders: What it should carry.

    Returns:
        How many orders were added.
    """
    standing = encounter.setdefault("medications", [])
    named = {str(order.get("drug_name")) for order in standing}
    added = [dict(order) for order in orders if str(order["drug_name"]) not in named]
    standing.extend(added)
    return len(added)


def the_diagnosis_added(encounter: Dict[str, Any], diagnosis: Dict[str, Any]) -> int:
    """Add a diagnosis a visit made and did not record, in place.

    Args:
        encounter: The visit, corrected in place.
        diagnosis: The diagnosis it made.

    Returns:
        1 if it was added, 0 if it already stood.
    """
    diagnoses = encounter["metadata"].setdefault("diagnoses", [])
    if any(entry.get("icd10_code") == diagnosis["icd10_code"] for entry in diagnoses):
        return 0
    diagnoses.append(dict(diagnosis))
    return 1


def the_film_added(encounter: Dict[str, Any]) -> int:
    """Add the chest film the admission took, in place.

    Args:
        encounter: The visit, corrected in place.

    Returns:
        1 if it was added, 0 if it already stood.
    """
    films = encounter.setdefault("imaging_results", [])
    if any(str(film.get("anatomical_site")) == WHAT_THE_FILM_SHOWED["anatomical_site"]
           for film in films):
        return 0
    films.append(dict(WHAT_THE_FILM_SHOWED))
    return 1


def the_record_settled(encounters: List[Dict[str, Any]], patient: Dict[str, Any],
                       record: Dict[str, Any]) -> Dict[str, int]:
    """Give one record's pancreatitis a cause and its tuberculosis a first day, in place.

    Args:
        encounters: Her visits, corrected in place.
        patient: Her patient entry, whose timeline is corrected in place.
        record: Her conversations, which quote the timeline.

    Returns:
        A tally of what changed, by what it was.
    """
    counted: Dict[str, int] = {}

    def tally(what: str, how_many: int) -> None:
        if how_many:
            counted[what] = counted.get(what, 0) + how_many

    for encounter in encounters:
        index = encounter["metadata"]["event_index"]
        if index == THE_PANCREATITIS:
            tally("a line blaming a drink she does not take",
                  the_prose_settled(encounter, AS_THE_PANCREATITIS_READS))
            tally("the treatment the flare it presented needs",
                  the_order_added(encounter, (AS_THE_FLARE_IS_TREATED,)))
        if index == THE_ADMISSION_THAT_FOUND_IT:
            tally("a line that now records where the tuberculosis was found",
                  the_prose_settled(encounter, AS_THE_ADMISSION_FOUND_IT))
            tally("the diagnosis that admission made", the_diagnosis_added(encounter,
                                                                          A_SECOND_DIAGNOSIS))
            tally("the intensive phase it started",
                  the_order_added(encounter, AS_THE_INTENSIVE_PHASE_IS_ORDERED))
            tally("the film it was found on", the_film_added(encounter))
        if index == THE_REVIEW_ON_TREATMENT:
            tally("a line calling the second month the fifth",
                  the_prose_settled(encounter, AS_THE_REVIEW_READS))
    settled = 0
    for entry in patient.get("expected_event_timeline") or []:
        was = str(entry.get("encounter_summary") or "")
        corrected = was
        for said, instead in AS_THE_SUMMARY_READS:
            corrected = corrected.replace(said, instead)
        if corrected != was:
            entry["encounter_summary"] = corrected
            said_everywhere(record, ((was, corrected),))
            settled += 1
    tally("a planned summary that said the same thing", settled)
    return counted


def _cohort(dry_run: bool) -> Dict[str, int]:
    """Let the one record whose illnesses do not fit its patient's life fit it."""
    emr = json.loads((DATA_DIR / EMR_FILE).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / PATIENTS_FILE).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / SEED_FILE).read_text(encoding="utf-8"))
    patient = next(entry for entry in patients if entry["mrn_no"] == WHOSE_RECORD)
    counted = the_record_settled(emr.get(WHOSE_RECORD) or [], patient,
                                 seeds.get(WHOSE_RECORD) or {})
    if counted and not dry_run:
        for path, held in ((EMR_FILE, emr), (PATIENTS_FILE, patients), (SEED_FILE, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let each illness fit the life it happened in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"train": _cohort(arguments.dry_run)}, indent=1))


if __name__ == "__main__":
    main()
