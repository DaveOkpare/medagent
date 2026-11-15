"""Let every record state one age for its patient, the one its own chart gives.

Three hundred and nineteen records open with a line naming whose mother, daughter or son is
speaking and how old they are. Four of those lines disagree with the header beside them, and the
side that is wrong is not the same in all four.

Two are children whose header age their own visit contradicts. A header gives the age at the
session, the visit sits a stated interval before it, and in both the age the visit implies is the
one every measured thing in it disagrees with:

    EV000361    one year old at a session her encephalitis admission precedes by nine months,
                which puts the admission at three months. Her chart weighs her 8.7 kg at 79.4 cm,
                which is a girl of about fifteen months on this corpus's own median table; her
                aciclovir is 100 mg, which is the 10 mg/kg a child over three months is given for
                herpes encephalitis and not the 20 mg/kg a younger infant needs; her diazepam is
                3 mg, which is 0.34 mg/kg of the weight recorded; and her ward note has her
                following simple commands and resuming spontaneous vocalisation, neither of which
                a three-month-old does. The age becomes two, which dates the admission to fifteen
                months.
    PT000610    one year old at a session her gastroenteritis visit precedes by five months, which
                puts the visit at seven months. Her chart weighs her 12.2 kg at 88.9 cm, which no
                seven-month-old is, and both of her intravenous orders are computed from that
                weight: Ringer's lactate 370 mL is 30 mL a kilogram, the bolus a child in severe
                dehydration is given, and ondansetron 2 mg is the dose for eight to fifteen
                kilograms. The age becomes three, which dates the visit to thirty-one months and
                reads her as the slightly small child her figures describe.

Raising the age is the cheaper repair in both. The anthropometrics, the fluid volume and both drug
doses agree with each other and are quoted in prose as well; the age is asserted only in the
header, in the occupation beside it and in the line naming whose mother is speaking. Neither record
cites its own interval anywhere, so the visit keeps its date and the person grows into it. The
occupation follows, because this corpus writes a child's as the word for their age: a girl of two
is "None (toddler)" and a girl of three "None (pre-school age)".

The other two are the reverse. Nothing in either record measures an age, so the header stands and
the line comes to it:

    PT000714    seventy-nine, and the line says eighty. Her own admission note, dated 1.2 years
                back, calls her a seventy-eight-year-old, which is the header's age and not the
                line's.
    PT000723    ninety, and the line says ninety-one, with nothing else in the record stating an
                age at all.

`let_the_record_fit_the_person_it_is_about` holds the occupation correction for every record whose
occupation was read against a settled age; the two children are here instead because the age itself
is what moved.

Usage:
    python src/sampling/let_a_record_state_one_age_for_its_patient.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
COHORT_FILES: Dict[str, str] = {"main": "patients.json", "eval": "patient_eval.json"}

WHERE_THE_AGE_IS = "age"
WHERE_THE_OCCUPATION_IS = "occupation"
WHERE_THE_SPEAKER_IS = "proxy_details"

# Grown with the seventy-five patients `let_a_serial_catastrophe_go_to_its_own_patient`
# minted to take the surplus severe presentations off the records carrying too many. The
# count is the population's rather than a new kind of fault.
LINES_NAMING_A_SPEAKER_AND_AN_AGE = 339


class AsTheHeaderReads(NamedTuple):
    """One child whose stated age their own visit contradicts, and the age the visit gives."""

    cohort: str
    mrn: str
    was: int
    instead: int
    occupation_was: str
    occupation: str
    speaker_was: str
    speaker: str


AS_THE_HEADER_READS: Tuple[AsTheHeaderReads, ...] = (
    AsTheHeaderReads("eval", "EV000361", 1, 2,
                     "None (infant)", "None (toddler)",
                     "Mother presenting concerns for her 1-year-old daughter",
                     "Mother presenting concerns for her 2-year-old daughter"),
    AsTheHeaderReads("main", "PT000610", 1, 3,
                     "Not applicable (infant)", "None (pre-school age)",
                     "Mother presenting concerns for her 1-year-old daughter",
                     "Mother presenting concerns for her 3-year-old daughter"),
)


class AsTheSpeakerReads(NamedTuple):
    """One line reciting an age a year above the header it sits beside."""

    cohort: str
    mrn: str
    was: str
    instead: str


AS_THE_SPEAKER_READS: Tuple[AsTheSpeakerReads, ...] = (
    AsTheSpeakerReads("main", "PT000714",
                      "her 80-year-old mother", "her 79-year-old mother"),
    AsTheSpeakerReads("main", "PT000723",
                      "her 91-year-old mother", "her 90-year-old mother"),
)

RECORDS_WHOSE_AGE_MOVES = len(AS_THE_HEADER_READS)
RECORDS_WHOSE_LINE_MOVES = len(AS_THE_SPEAKER_READS)


def the_header_settled(patient: Dict[str, Any], row: AsTheHeaderReads) -> int:
    """Bring one child's age, and the two fields that recite it, to the age their chart gives.

    Args:
        patient: The patient, edited in place.
        row: The header as it reads and as it should.

    Returns:
        How many of the three fields moved.

    Raises:
        ValueError: If a field holds neither the age it was measured at nor the one it moves to.
    """
    settled = 0
    for where, was, instead in ((WHERE_THE_AGE_IS, row.was, row.instead),
                                (WHERE_THE_OCCUPATION_IS, row.occupation_was, row.occupation),
                                (WHERE_THE_SPEAKER_IS, row.speaker_was, row.speaker)):
        held = patient.get(where)
        if held == instead:
            continue
        if held != was:
            msg = f"{row.mrn}'s {where} holds {held!r}, not {was!r}"
            raise ValueError(msg)
        patient[where] = instead
        settled += 1
    return settled


def the_speaker_settled(patient: Dict[str, Any], row: AsTheSpeakerReads) -> int:
    """Bring one speaker's line to the age its own header states.

    Args:
        patient: The patient, edited in place.
        row: The clause as it reads and as it should.

    Returns:
        1 if the line moved, 0 if it already reads that way.

    Raises:
        ValueError: If the line recites neither age.
    """
    held = patient.get(WHERE_THE_SPEAKER_IS)
    if not isinstance(held, str) or row.instead in held:
        return 0
    if row.was not in held:
        msg = f"{row.mrn} does not hold {row.was!r}"
        raise ValueError(msg)
    patient[WHERE_THE_SPEAKER_IS] = held.replace(row.was, row.instead)
    return 1


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Settle one cohort.

    Args:
        cohort: "main" or "eval".
        dry_run: Report without writing.

    Returns:
        What moved, by reason.
    """
    patients_path = DATA_DIR / COHORT_FILES[cohort]
    patients = read(patients_path)
    held = {str(one["mrn_no"]): one for one in patients}
    counted = {
        "a stated age its own chart contradicts":
            sum(the_header_settled(held[row.mrn], row) for row in AS_THE_HEADER_READS
                if row.cohort == cohort and row.mrn in held),
        "a line reciting an age its header does not":
            sum(the_speaker_settled(held[row.mrn], row) for row in AS_THE_SPEAKER_READS
                if row.cohort == cohort and row.mrn in held),
    }
    counted = {reason: how_many for reason, how_many in counted.items() if how_many}
    if counted and not dry_run:
        write(patients_path, patients)
    return counted


def main() -> None:
    """Let every record state one age for its patient."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
