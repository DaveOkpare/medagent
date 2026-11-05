"""
Documents the three chronic conditions a patient's list claims and no encounter of theirs records.

A condition named on a problem list and nowhere else in the record is a claim the record does not
support. Across both cohorts there are sixty such claims, and all but three of them turn out to be
something else: a hundred and thirteen patients have no encounters at all by design, so nothing
could appear in them; PT000328's amputation is recorded as a prosthesis and a stump rather than by
the word; PT000006's epilepsy is recorded as levetiracetam and carbamazepine.

Three are real, and each one is missing the same thing -- the treatment that would prove it:

    PT000006  Parkinson's disease, through twenty-five encounters, two of them polypharmacy
              reviews that list no drugs at all
    PT000089  hypertension, through ten encounters, with every recorded blood pressure normal --
              which is what treated hypertension looks like, if anything treats it
    EV000385  "Epilepsy, on treatment", in a record whose one encounter names no anticonvulsant

So each gets the drug its own label implies, on an encounter where that drug belongs -- a
polypharmacy review that lists none, and two routine outpatient visits -- and is named on that
visit's problem list, because a drug alone documents a condition only to a reader who already knows
what it treats. The conditions stay on the lists they were always on, which is what keeps the
cohort's condition distribution where it was; what changes is that the record now shows them. Levetiracetam rather than carbamazepine for a ninety-two-year-old,
because carbamazepine causes hyponatraemia in the very old and this corpus already stocks the other.

Two records assert something else they do not show. PT000074's lupus follow-up opens by saying the
radical hysterectomy her cervical cancer visit referred her for "has since been carried out", and
no code of hers names it -- so the physiotherapy for a surgical recovery she presents a week later
stands on that one sentence. The visit that reports the operation gains the history it is
reporting; her chart holds no admission for the operation, and nothing here invents one, because
the corpus carries an operation as history reported at the next visit and writes no theatre
encounter for an elective resection. That sentence is the generator's, written into ten records;
`let_a_reported_operation_follow_the_visit_that_arranged_it` takes it off the four whose visit
before arranged nothing. Hers is one of the six it earns.

PT000681's middle asthma review classifies her
control as "partly controlled", which is a judgement about lung function, and records none -- the
only asthma review in either cohort that does not, against twenty-eight that do. Her visit before
it and her visit after it both measure a peak expiratory flow of 78 per cent of predicted, so the
reading the review is missing sits between two that are known.

Usage:
    python src/sampling/let_the_record_show_the_illness_the_list_claims.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json"),
                "eval": ("patient_eval.json", "emr_eval.json")}


class AsItShouldRead(NamedTuple):
    """One standing prescription, as an encounter records it.

    Attributes:
        drug_name: The drug.
        dosage: How much.
        dosage_unit: In what unit.
        frequency: How often.
        highlight: How the timeline names it.
        diagnosis: What the visit is treating, as the problem list should name it.
        icd10_code: Its code.
    """

    drug_name: str
    dosage: float
    dosage_unit: str
    frequency: str
    highlight: str
    diagnosis: str
    icd10_code: str


# The treatment each unsupported condition implies, and the visit it belongs on.
THE_TREATMENT_THE_LABEL_IMPLIES = {
    ("PT000006", 17): AsItShouldRead("levodopa/carbidopa", 100.0, "mg", "three times daily",
                                     "levodopa/carbidopa 100/25 mg three times daily",
                                     "Parkinson's disease", "G20"),
    ("PT000089", 1): AsItShouldRead("amlodipine", 5.0, "mg", "once daily",
                                    "amlodipine 5 mg once daily",
                                    "Essential hypertension", "I10"),
    ("EV000385", 1): AsItShouldRead("levetiracetam", 500.0, "mg", "twice daily",
                                    "levetiracetam 500 mg twice daily",
                                    "Epilepsy", "G40.9"),
}
LONG_TERM = "long-term"

# What a note classifies without recording the measurement the classification rests on, and where
# in the examination the measurement belongs.
AFTER_THE_EXAMINATION = "Respiratory examination: lungs clear to auscultation at rest."
THE_MEASUREMENT_THE_NOTE_RESTS_ON = {
    ("PT000681", 2): (AFTER_THE_EXAMINATION,
                      f"{AFTER_THE_EXAMINATION} Peak expiratory flow 76 % of predicted."),
}
BY_MOUTH = "oral"


class AnOperationTheNoteRecords(NamedTuple):
    """One operation a note reports as done, as the visit's problem list should name it.

    Attributes:
        diagnosis: The standing state the operation left, as the list should name it.
        icd10_code: Its code.
    """

    diagnosis: str
    icd10_code: str


# What a note reports as done and no code of the visit names. PT000074's cervical cancer visit
# refers her for "radical hysterectomy or chemoradiation depending on final staging", and the lupus
# follow-up a fortnight later says the hysterectomy "has since been carried out". That sentence is
# the only place in her record the operation appears, so nothing reading codes can see it, and the
# physiotherapy for a surgical recovery she presents a week afterwards stands on prose alone. Her
# chart holds no admission for the operation and this does not invent one: it names on the visit
# that reports the operation the history that visit is reporting, in the corpus's own words for a
# body part an operation has taken.
THE_OPERATION_THE_NOTE_RECORDS = {
    ("PT000074", 10): AnOperationTheNoteRecords(
        "Acquired absence of both cervix and uterus, status post radical hysterectomy", "Z90.710"),
}


def as_an_order(prescription: AsItShouldRead) -> Dict[str, Any]:
    """One standing prescription in the shape an encounter's medication list holds.

    Args:
        prescription: The drug, dose and frequency.

    Returns:
        The medication entry.
    """
    return {"drug_name": prescription.drug_name, "dosage": prescription.dosage,
            "dosage_unit": prescription.dosage_unit, "route": BY_MOUTH,
            "frequency": prescription.frequency, "duration": LONG_TERM,
            "adherence_status_verified": True}


def already_ordered(encounter: Dict[str, Any], drug_name: str) -> bool:
    """Whether an encounter already orders a drug.

    Args:
        encounter: The visit.
        drug_name: The drug.

    Returns:
        Whether it is already on the list.
    """
    return any(str(order.get("drug_name")) == drug_name
               for order in encounter.get("medications") or [])


def the_event_index_of(encounter: Dict[str, Any]) -> Any:
    """Which planned event an encounter is, however deeply its metadata is nested."""
    for holder in (encounter, encounter.get("note") or {}):
        index = (holder.get("metadata") or {}).get("event_index")
        if index is not None:
            return index
    return None


def the_highlights_of(patient: Dict[str, Any], event_index: Any, kind: str) -> List[str]:
    """The highlights of one kind the timeline keeps for one event, ready to add to.

    Args:
        patient: The patient.
        event_index: Which event.
        kind: Which highlights, as `key_highlights` names them.

    Returns:
        The list itself, so adding to it changes the timeline.
    """
    for entry in patient.get("expected_event_timeline") or []:
        if entry.get("event_index") == event_index:
            return entry.setdefault("key_highlights", {}).setdefault(kind, [])
    return []


def the_diagnoses_of(encounter: Dict[str, Any]) -> List[Dict[str, str]]:
    """The problem list an encounter records, ready to add to.

    Args:
        encounter: The visit.

    Returns:
        The list itself, so adding to it changes the record.
    """
    for holder in (encounter, encounter.get("note") or {}):
        metadata = holder.get("metadata")
        if isinstance(metadata, dict) and "diagnoses" in metadata:
            return metadata["diagnoses"]
    return encounter.setdefault("metadata", {}).setdefault("diagnoses", [])


def said_on(listed: List[str], entry: str) -> bool:
    """Add one line to a list of highlights unless it is already there.

    Args:
        listed: The highlights, added to in place.
        entry: The line.

    Returns:
        Whether the line had to be added.
    """
    if entry in listed:
        return False
    listed.append(entry)
    return True


def coded_on(encounter: Dict[str, Any], diagnosis: str, icd10_code: str) -> bool:
    """Name a diagnosis on one visit's problem list unless it is already there.

    Args:
        encounter: The visit, corrected in place.
        diagnosis: The diagnosis, as the list should name it.
        icd10_code: Its code.

    Returns:
        Whether it had to be added.
    """
    diagnoses = the_diagnoses_of(encounter)
    if any(entry.get("name") == diagnosis for entry in diagnoses):
        return False
    diagnoses.append({"name": diagnosis, "icd10_code": icd10_code})
    return True


def the_treatment_written_down(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Write on one visit the treatment the patient's list implies, in place."""
    index = the_event_index_of(encounter)
    prescription = THE_TREATMENT_THE_LABEL_IMPLIES.get((patient["mrn_no"], index))
    if not prescription:
        return False
    written = False
    if not already_ordered(encounter, prescription.drug_name):
        encounter.setdefault("medications", []).append(as_an_order(prescription))
        written = True
    written = coded_on(encounter, prescription.diagnosis, prescription.icd10_code) or written
    for kind, entry in (("medication_highlights", prescription.highlight),
                        ("diagnosis_highlights", prescription.diagnosis)):
        written = said_on(the_highlights_of(patient, index, kind), entry) or written
    return written


def the_operation_written_down(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Name on one visit the operation its own note reports, in place."""
    index = the_event_index_of(encounter)
    carried_out = THE_OPERATION_THE_NOTE_RECORDS.get((patient["mrn_no"], index))
    if not carried_out:
        return False
    written = coded_on(encounter, carried_out.diagnosis, carried_out.icd10_code)
    return said_on(the_highlights_of(patient, index, "diagnosis_highlights"),
                   carried_out.diagnosis) or written


def the_measurement_written_down(patient: Dict[str, Any], encounter: Dict[str, Any]) -> bool:
    """Write into one visit's note the measurement its own classification rests on, in place."""
    reads = THE_MEASUREMENT_THE_NOTE_RESTS_ON.get(
        (patient["mrn_no"], the_event_index_of(encounter)))
    note = (encounter.get("note") or {}).get("note")
    if not reads or not isinstance(note, dict):
        return False
    was, instead = reads
    objective = str(note.get("objective") or "")
    # The replacement keeps the words it replaces, so it matches itself: without this guard the
    # measurement is appended again on every run.
    if instead in objective or was not in objective:
        return False
    note["objective"] = objective.replace(was, instead)
    return True


# What each repair is counted under, and the function that makes it.
THE_REPAIRS = {"the treatment the list implies, written down": the_treatment_written_down,
               "the operation its own note reports": the_operation_written_down,
               "the measurement its own classification rests on": the_measurement_written_down}


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Document what one patient's record asserts and does not show, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many of each repair was made.
    """
    counted: Dict[str, int] = {}
    for correction, repair in THE_REPAIRS.items():
        for encounter in encounters:
            if repair(patient, encounter):
                counted[correction] = counted.get(correction, 0) + 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Document one cohort's unsupported conditions."""
    patients_file, emr_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        for correction, how_many in settled(patient, emr.get(patient["mrn_no"]) or []).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        write(DATA_DIR / patients_file, patients)
        write(DATA_DIR / emr_file, emr)
    return counted


def main() -> None:
    """Let the record show every illness its patient's list claims."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
