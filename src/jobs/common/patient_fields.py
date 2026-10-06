"""Flattens a data/patients.json record (nested `sociocultural`) into the flat kwargs dict
both prompt templates' .format(**fields) calls expect. Shared so eventplan and event_timeline
pull identical values for the fields they have in common -- one place to fix if a template
gains a new placeholder."""

from typing import Any, Dict


def _spoken(patient: Dict[str, Any]) -> str:
    """Every language a patient speaks, their own first, as a line a prompt can carry."""
    held = patient.get("language")
    spoken = [held] if isinstance(held, str) else list(held or [])
    return ", ".join(str(tongue) for tongue in spoken) or "Not recorded"


def flatten_patient_for_prompt(patient: Dict[str, Any]) -> Dict[str, Any]:
    sc = patient["sociocultural"]
    return {
        "patient_name": patient["name"],
        "mrn_no": patient["mrn_no"],
        "age": patient["age"],
        "sex": patient["sex"],
        "weight_kg": patient.get("weight_kg") if patient.get("weight_kg") is not None else "Not recorded",
        "height_cm": patient.get("height_cm") if patient.get("height_cm") is not None else "Not recorded",
        "nationality": patient["nationality"],
        "language": _spoken(patient),
        "background_conditions": ", ".join(patient["medical_conditions"]) or "None",
        "baseline_comorbidity_burden": patient["baseline_comorbidity_burden"],
        "tier": patient["tier"],
        "health_literacy": patient["health_literacy"],
        "has_disability": patient["has_disability"],
        "has_insurance": patient["has_insurance"],
        "residence_type": sc["residence_type"],
        "distance_to_nearest_facility_km": sc.get("distance_to_nearest_facility_km"),
        "traditional_medicine_use": sc["traditional_medicine_use"],
        "health_decision_maker": sc["health_decision_maker"],
        "socioeconomic_status": sc["socioeconomic_status"],
        "displacement_status": sc.get("displacement_status") or "Not displaced",
        "expected_num_encounters": patient["expected_num_encounters"],
    }
