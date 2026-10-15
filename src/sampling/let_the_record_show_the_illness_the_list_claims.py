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

One record asserts something else it does not show. PT000681's middle asthma review classifies her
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


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]]) -> Dict[str, int]:
    """Document the condition one patient's list claims and their record does not show, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, corrected in place.

    Returns:
        How many prescriptions were written.
    """
    counted: Dict[str, int] = {}
    for encounter in encounters:
        prescription = THE_TREATMENT_THE_LABEL_IMPLIES.get(
            (patient["mrn_no"], the_event_index_of(encounter)))
        if not prescription:
            continue
        written = False
        if not already_ordered(encounter, prescription.drug_name):
            encounter.setdefault("medications", []).append(as_an_order(prescription))
            written = True
        diagnoses = the_diagnoses_of(encounter)
        if not any(entry.get("name") == prescription.diagnosis for entry in diagnoses):
            diagnoses.append({"name": prescription.diagnosis,
                              "icd10_code": prescription.icd10_code})
            written = True
        index = the_event_index_of(encounter)
        for kind, entry in (("medication_highlights", prescription.highlight),
                            ("diagnosis_highlights", prescription.diagnosis)):
            listed = the_highlights_of(patient, index, kind)
            written = said_on(listed, entry) or written
        if written:
            counted["the treatment the list implies, written down"] = counted.get(
                "the treatment the list implies, written down", 0) + 1
    for encounter in encounters:
        reads = THE_MEASUREMENT_THE_NOTE_RESTS_ON.get(
            (patient["mrn_no"], the_event_index_of(encounter)))
        if not reads:
            continue
        note = (encounter.get("note") or {}).get("note")
        was, instead = reads
        # The replacement keeps the words it replaces, so it matches itself: without this guard
        # the measurement is appended again on every run.
        if isinstance(note, dict) and instead in str(note.get("objective") or ""):
            continue
        if isinstance(note, dict) and was in str(note.get("objective") or ""):
            note["objective"] = str(note["objective"]).replace(was, instead)
            counted["the measurement its own classification rests on"] = counted.get(
                "the measurement its own classification rests on", 0) + 1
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
