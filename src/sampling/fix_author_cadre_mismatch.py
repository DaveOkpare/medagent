"""
Fixes 41 data/emr.json encounters where note.author_role was assigned the
WRONG cadre entirely: every one of these 41 has a "Dr. <Name>" author --
naming convention this corpus otherwise reserves for schema.profession.Doctor
-- but a `specialty` value from a non-clinical cadre's pool instead (a
Doctor.specialty Literal is a fixed enum; these 41 hold values like "General
Laboratory Technician", "Disease Surveillance Officer", "Epidemiologist",
"Clinical Pharmacology", "Hospital Pharmacy", "Environmental Health Officer",
"Hematology" -- none of which are valid Doctor specialties, but which DO
validate as a different AnyHealthProfessional Union member (LaboratoryScientist/
PublicHealthOfficer/Pharmacist), so EMRTimelineEvent.model_validate never
caught it). Every one of the 41 also independently diagnoses AND prescribes in
the same encounter -- clinical scope no Laboratory Scientist, Pharmacist, or
Public Health Officer cadre has in any real health system -- which is what a
validating clinician would flag immediately: "why is a lab technician
prescribing amlodipine for hypertension?"

Confirmed via schema.profession.Doctor.facility_tier's absence on all 41 (only
Doctor carries a facility_tier field) that these were never intended as Doctor
records in the first place at the JSON level -- this fix promotes them to a
real Doctor shape {name, sex, specialty, facility_tier}, keeping name/sex as
already generated and assigning:
  - specialty: rule-based on the encounter's own diagnoses/linked_condition
    (dermatology-pattern conditions -> Dermatology, Type 1 diabetes/thyroid/
    osteoporosis -> Endocrinology, HIV -> Infectious Disease, an Emergency
    Department encounter -> Emergency Medicine, everything else -- routine
    PHC chronic-disease-cluster or acute complaint management -- -> General
    Practitioner / Family Medicine or Internal Medicine for genuinely
    multi-system chronic cases), matching how the rest of the corpus's real
    Doctor authors are distributed across specialties for the same kind of
    presentation.
  - facility_tier: the modal facility_tier already used by this SAME patient's
    other, correctly-shaped Doctor-authored encounters (continuity of care --
    a patient's PHC doctor doesn't change facility tier between visits), with
    an Emergency Department encounter always getting 'District/General
    Hospital' regardless of that patient's usual PHC tier (an ED presentation
    is not the same visit as their routine outpatient follow-up), falling back
    to 'Primary Health Centre' when the patient has no other Doctor-authored
    encounter to borrow from.

Usage:
    python src/sampling/fix_author_cadre_mismatch.py [--dry-run]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from data.emr_store import load_emr, save_emr
from schema.EMR import EMRTimelineEvent

_NON_CLINICAL_SPECIALTIES = {
    "General Laboratory Technician", "Medical Microbiology", "Hematology", "Clinical Chemistry",
    "Histopathology", "Blood Bank/Transfusion",  # LaboratoryScientist
    "Community Pharmacy", "Hospital Pharmacy", "Clinical Pharmacology", "Pharmacovigilance",  # Pharmacist
    "Epidemiologist", "Disease Surveillance Officer", "Health Promotion Officer",
    "Environmental Health Officer",  # PublicHealthOfficer
}

_DERM_KEYWORDS = ("vitiligo", "dermatitis", "eczema", "psoriasis", "acne")


def infer_specialty(diagnoses: List[str], linked_condition: Optional[str], setting: str) -> str:
    if setting == "Emergency Department":
        return "Emergency Medicine"
    text = " | ".join(diagnoses + [linked_condition or ""]).lower()
    if any(k in text for k in _DERM_KEYWORDS):
        return "Dermatology"
    if "type 1 diabetes" in text:
        return "Endocrinology"
    if "hiv" in text:
        return "Infectious Disease"
    if "osteoporosis" in text or "graves" in text or "hyperthyroidism" in text or "hypothyroidism" in text:
        return "Endocrinology"
    if sum(k in text for k in ("heart failure", "copd", "atrial fibrillation", "cirrhosis")) >= 2:
        return "Internal Medicine"
    return "General Practitioner / Family Medicine"


def infer_facility_tier(setting: str, borrowed_tiers: List[str]) -> str:
    if setting == "Emergency Department":
        return "District/General Hospital"
    if borrowed_tiers:
        return Counter(borrowed_tiers).most_common(1)[0][0]
    return "Primary Health Centre"


def apply_fixes(emr_by_mrn: Dict[str, List[Dict[str, Any]]]) -> int:
    n_fixed = 0
    for mrn, events in emr_by_mrn.items():
        doctor_tiers = [
            e["note"]["author_role"]["facility_tier"] for e in events
            if "facility_tier" in e["note"]["author_role"]
            and e["note"]["author_role"].get("specialty") not in _NON_CLINICAL_SPECIALTIES
        ]
        for event in events:
            author = event["note"]["author_role"]
            spec = author.get("specialty")
            has_dx = bool(event["metadata"]["diagnoses"])
            has_meds = bool(event.get("medications"))
            if spec not in _NON_CLINICAL_SPECIALTIES or not (has_dx or has_meds):
                continue
            setting = event["metadata"]["setting"]
            new_specialty = infer_specialty(
                [d["name"] for d in event["metadata"]["diagnoses"]],
                event["metadata"].get("linked_condition"),
                setting,
            )
            new_tier = infer_facility_tier(setting, doctor_tiers)
            event["note"]["author_role"] = {
                "name": author["name"],
                "sex": author["sex"],
                "specialty": new_specialty,
                "facility_tier": new_tier,
            }
            n_fixed += 1
    return n_fixed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    emr_by_mrn = load_emr()
    n_fixed = apply_fixes(emr_by_mrn)
    print(f"Fixed {n_fixed} author_role cadre mismatches.")

    errors = 0
    for mrn, events in emr_by_mrn.items():
        for event in events:
            try:
                EMRTimelineEvent.model_validate(event)
            except Exception as ex:
                errors += 1
                print(f"VALIDATION ERROR {mrn}#{event['metadata']['event_index']}: {ex}")
    print(f"Validation errors: {errors}")
    if errors:
        print("Refusing to write data/emr.json due to validation errors above.")
        return

    if args.dry_run:
        print("--dry-run: not writing data/emr.json.")
        return

    save_emr(emr_by_mrn)
    print("Wrote fixes to data/emr.json.")


if __name__ == "__main__":
    main()
