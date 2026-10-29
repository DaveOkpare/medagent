"""
Lets a pregnancy on a chart be one the record's own header allows.

A hundred and twenty-seven visits carry an incidental pregnancy as a secondary diagnosis, naming
the gestation in weeks. That reading is checkable against the biodata header: add the gestation to
the time since the visit, and a sum past term says the pregnancy has ended, which is what a header
saying "History of prior pregnancy (not currently pregnant or breastfeeding)" means. A hundred and
twenty-two of the hundred and twenty-seven agree with their header that way.

Five do not, and three of those five are answered by the record rather than by the arithmetic.
Afua’s eight-week pregnancy is the one her ruptured tubal ectopic ended at the same visit, so she
is not pregnant now. Two of Blessing’s readings land at forty and forty-one weeks, which is term,
and her header says she is breastfeeding after delivery.

Two are faults, and they divide by what the rest of the record says.

Mariam’s intensive-care admission for delirium tremens five months ago codes a five-week
pregnancy and mentions it nowhere else -- not in the note, not in the diagnosis highlights, not in
the summary, and not in the one conversation that cites the visit. Nothing rests on it, and by the
arithmetic she would be six months pregnant with a header that says she is not. The diagnosis
comes off.

Fadzai’s is the other way. Her inpatient admission for a cannabis-induced psychotic disorder six
months ago has an obstetric review confirming the eight-week gestation, records no obstetric
complication, and discharges her with a plan to attend a first-trimester antenatal booking within
two weeks. Three sentences rest on the pregnancy, so it is the header that moved: she is
thirty-three weeks pregnant now, and the header says so. That the record then holds no antenatal
visit is what a record that stops does; the plan asked her to attend one and this chart does not
say she did.

Usage:
    python src/sampling/let_a_pregnancy_be_one_the_header_allows.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
PATIENT_FILES = {"train": "patients.json", "eval": "patient_eval.json"}

# What was measured, as the docstring sets it out. A re-run finds nothing.
VISITS_CODING_AN_INCIDENTAL_PREGNANCY = 127
OF_THOSE_THE_ARITHMETIC_AND_THE_HEADER_AGREE_ON = 122
OF_THOSE_THE_ARITHMETIC_FAULTS = 5
OF_THOSE_THE_RECORD_ANSWERS = 3
DIAGNOSES_WITHDRAWN = 1
HEADERS_THE_RECORD_MOVED = 1
# Term, after which a pregnancy named at a past visit has ended.
A_PREGNANCY_RUNS_WEEKS = 42

A_HEADER_SAYING_SHE_IS_PREGNANT = "Currently pregnant"


class AsThePregnancyIsWithdrawn(NamedTuple):
    """One incidental pregnancy nothing in its record rests on."""

    mrn: str
    index: int
    diagnosis: str
    reason: str


class AsTheHeaderShouldRead(NamedTuple):
    """One header the record's own obstetric prose moves."""

    mrn: str
    was: str
    instead: str
    reason: str


AS_THE_PREGNANCY_IS_WITHDRAWN: Tuple[AsThePregnancyIsWithdrawn, ...] = (
    AsThePregnancyIsWithdrawn(
        "PT001225", 1, "Pregnant state, incidental (5 weeks' gestation)",
        "the note, the highlights, the summary and the one conversation citing the visit all pass "
        "over it, and the header says she is not pregnant now"),
)

AS_THE_HEADER_SHOULD_READ: Tuple[AsTheHeaderShouldRead, ...] = (
    AsTheHeaderShouldRead(
        "PT001411", "History of prior pregnancy (not currently pregnant or breastfeeding)",
        A_HEADER_SAYING_SHE_IS_PREGNANT,
        "an obstetric review confirmed the gestation, no complication was recorded, and the "
        "discharge plan sends her to an antenatal booking"),
)


def the_visit_at(events: Any, index: int) -> Optional[Dict[str, Any]]:
    """One visit of a chart, found by the index it numbers itself with."""
    return next((event for event in events or []
                 if (event.get("metadata") or {}).get("event_index") == index), None)


def the_pregnancy_withdrawn(visit: Dict[str, Any], row: AsThePregnancyIsWithdrawn) -> bool:
    """Take one incidental pregnancy off the visit that codes it, in place.

    Args:
        visit: The encounter, corrected in place.
        row: The reading by hand.

    Returns:
        Whether a diagnosis came off.
    """
    metadata = visit.get("metadata") or {}
    coded = metadata.get("diagnoses")
    if not isinstance(coded, list):
        return False
    kept = [one for one in coded if str(one.get("name") or "") != row.diagnosis]
    if len(kept) == len(coded):
        return False
    metadata["diagnoses"] = kept
    return True


def the_header_of(patient: Dict[str, Any], row: AsTheHeaderShouldRead) -> bool:
    """Settle one header to the pregnancy its own record describes, in place.

    Args:
        patient: The patient, corrected in place.
        row: The reading by hand.

    Returns:
        Whether the header changed.
    """
    if str(patient.get("pregnancy_status") or "") != row.was:
        return False
    patient["pregnancy_status"] = row.instead
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Let one cohort's pregnancies be ones their headers allow."""
    chart_file, patient_file = CHART_FILES[cohort], PATIENT_FILES[cohort]
    charts = json.loads((DATA_DIR / chart_file).read_text(encoding="utf-8"))
    patients = json.loads((DATA_DIR / patient_file).read_text(encoding="utf-8"))
    counted = {"incidental pregnancies nothing in the record rests on": 0,
               "headers the record’s own obstetric prose moved": 0}
    keys = list(counted)
    for row in AS_THE_PREGNANCY_IS_WITHDRAWN:
        if row.mrn not in charts:
            continue
        visit = the_visit_at(charts[row.mrn], row.index)
        if visit is None:
            msg = f"{row.mrn} holds no visit {row.index}"
            raise ValueError(msg)
        counted[keys[0]] += the_pregnancy_withdrawn(visit, row)
    for patient in patients:
        for row in AS_THE_HEADER_SHOULD_READ:
            if row.mrn == patient.get("mrn_no"):
                counted[keys[1]] += the_header_of(patient, row)
    if not dry_run:
        write(DATA_DIR / chart_file, charts)
        write(DATA_DIR / patient_file, patients)
    return counted


def main() -> None:
    """Let a pregnancy on a chart be one the record's own header allows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in CHART_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
