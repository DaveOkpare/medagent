"""
JSON I/O + validation for data/patients.json. Pure plumbing -- no sampling
logic (sampling/patient.py) and no persona content (that's generated per
batch and handed to append_patients). Assumes `src` is already on sys.path,
matching every other module in this repo (from schema.X import Y).
"""

import json
import pathlib
from typing import Any, Dict, List

from schema.patients import PatientBiodata

DATA_PATH = pathlib.Path(__file__).parent / "patients.json"


def load_patients() -> List[Dict[str, Any]]:
    if not DATA_PATH.exists():
        return []
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def validate_patients(patients: List[Dict[str, Any]]) -> None:
    """Raises pydantic.ValidationError on the first invalid record -- fix upstream before appending."""
    for p in patients:
        PatientBiodata.model_validate(p)


def check_collisions(new_patients: List[Dict[str, Any]], existing: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    existing_mrns = {p["mrn_no"] for p in existing}
    existing_names = {p["name"].strip().lower() for p in existing}
    batch_mrns_seen: set = set()
    batch_names_seen: set = set()

    mrn_collisions, name_collisions = [], []
    for p in new_patients:
        mrn, name = p["mrn_no"], p["name"].strip().lower()
        if mrn in existing_mrns or mrn in batch_mrns_seen:
            mrn_collisions.append(p["mrn_no"])
        if name in existing_names or name in batch_names_seen:
            name_collisions.append(p["name"])
        batch_mrns_seen.add(mrn)
        batch_names_seen.add(name)

    return {"mrn_collisions": mrn_collisions, "name_collisions": name_collisions}


def append_patients(new_patients: List[Dict[str, Any]]) -> int:
    """Validates against PatientBiodata, checks MRN/name collisions against the existing file, then appends. Returns the new total count."""
    validate_patients(new_patients)
    existing = load_patients()

    collisions = check_collisions(new_patients, existing)
    if collisions["mrn_collisions"] or collisions["name_collisions"]:
        raise ValueError(f"Collision(s) detected, refusing to append: {collisions}")

    existing.extend(new_patients)
    DATA_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return len(existing)


def summarize(patients: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Quick distribution snapshot for a post-batch sanity check."""
    from collections import Counter
    return {
        "count": len(patients),
        "language": dict(Counter(p["language"] for p in patients)),
        "sex": dict(Counter(p["sex"] for p in patients)),
        "baseline_comorbidity_burden": dict(Counter(p["baseline_comorbidity_burden"] for p in patients)),
        "has_clinical_notes_false_pct": round(100 * sum(1 for p in patients if not p["has_clinical_notes"]) / len(patients), 1) if patients else 0,
        "age_min_max_mean": (min(p["age"] for p in patients), max(p["age"] for p in patients), round(sum(p["age"] for p in patients) / len(patients), 1)) if patients else None,
    }
