"""
Gives every patient a dispatchable address, coordinates and callback number.

An emergency dispatch request carries where the patient is and how to ring them back, and a
benchmark that grades a model on filling those in cannot hand it a region name and no phone
number. Each patient's stored address already named the right town; this pass keeps that
town, puts a street or compound in front of it in the local convention, names the principal
town where only a region was given, and adds coordinates that fall on that town and a mobile
number on a prefix the patient's own country issues (data/geography.py).

Every value is a stable function of the patient's MRN, so re-running changes nothing and a
patient keeps the same address and number across regenerations.

Usage:
    python src/sampling/backfill_dispatch_contact.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.geography import coordinates_for, locality_in, phone_number, street_address
from schema.patients import PatientBiodata

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COHORT_FILES: Tuple[Tuple[str, str], ...] = (("train", "patients.json"), ("eval", "patient_eval.json"))
_DEFAULT_RESIDENCE = "Urban"


def dispatch_contact(patient: Dict[str, Any]) -> Dict[str, Any]:
    """The address, coordinates and phone number a dispatch request needs for one patient.

    Args:
        patient: One `PatientBiodata` record, whose `address` already names a town or region.

    Returns:
        The three fields to write onto the record.
    """
    key = patient["mrn_no"]
    residence = (patient.get("sociocultural") or {}).get("residence_type") or _DEFAULT_RESIDENCE
    latitude, longitude = coordinates_for(patient["address"], patient["nationality"])
    return {
        "address": street_address(patient["nationality"], residence, locality_in(patient["address"]), key),
        "coordinates": {"lat": latitude, "lng": longitude},
        "phone_number": phone_number(patient["nationality"], key),
    }


def already_dispatchable(patient: Dict[str, Any]) -> bool:
    """Whether this patient's address has already been given street-level detail.

    Args:
        patient: One `PatientBiodata` record.

    Returns:
        `True` when a previous run has written all three fields and the address still agrees.
    """
    if not patient.get("coordinates") or not patient.get("phone_number"):
        return False
    return patient["address"] == dispatch_contact(patient)["address"]


def backfill(patients: List[Dict[str, Any]]) -> Counter:
    """Write the dispatch contact fields onto every patient that lacks them, in place.

    Args:
        patients: The cohort's patient records.

    Returns:
        Counts of patients written and patients already complete.
    """
    counts: Counter = Counter()
    for patient in patients:
        if already_dispatchable(patient):
            counts["unchanged"] += 1
            continue
        patient.update(dispatch_contact(patient))
        PatientBiodata.model_validate(patient)
        counts["written"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name, patients_file in COHORT_FILES:
        path = DATA_DIR / patients_file
        patients = json.loads(path.read_text(encoding="utf-8"))
        counts = backfill(patients)
        print(f"{name}: {counts['written']} patients given a dispatchable address, coordinates and phone number "
              f"({counts['unchanged']} already had them)")
        if not arguments.dry_run:
            path.write_text(json.dumps(patients, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
