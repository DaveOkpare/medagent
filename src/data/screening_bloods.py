"""The bloods a ward sends on arrival, as this patient's own rather than as a template.

An admission screen is six numbers a ward draws before it knows what it is dealing with. The corpus
held two sets of them -- one normal, one septic-looking -- and picked between the two on the severity
flag, so a hundred and thirty-eight admissions share one screen: haemoglobin 9.6, white cells 16.6,
sodium 130, potassium 3.2, creatinine 158, glucose 3.1. It sits on scabies, on migraine, on
chickenpox, on Parkinson's disease and on a dental abscess, none of which does that to anybody's
blood.

Here each number is drawn from the band that patient's own age and sex put it in, reproducibly from
their record number, so two patients never share a screen. Where the illness really is systemic --
sepsis, shock, cholera, a severe malaria -- the same numbers are moved off that patient's normal in
the direction the illness moves them, which keeps the finding and loses the template.
"""

import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from data.paediatric_reference import ADULT_FROM_AGE, ceiling_for, written_range

# (parameter, unit, the normal band for an adult, how many decimals the result is written to).
SCREEN = (
    ("Haemoglobin", "g/dL", (12.0, 16.0), 1),
    ("White cell count", "x10^9/L", (4.0, 11.0), 1),
    ("Sodium", "mmol/L", (135.0, 145.0), 0),
    ("Potassium", "mmol/L", (3.5, 5.1), 1),
    ("Creatinine", "umol/L", (60.0, 110.0), 0),
    ("Random blood glucose", "mmol/L", (3.9, 7.8), 1),
)
# A woman's haemoglobin band sits lower than a man's, and a child's lower again.
HAEMOGLOBIN_BANDS = {"F": (11.5, 15.5), "M": (13.0, 17.0)}
CHILD_HAEMOGLOBIN_BAND = (10.5, 13.5)
# A child's white cell count runs higher than an adult's, and their glucose a little lower.
CHILD_BANDS = {"White cell count": (5.0, 15.0), "Random blood glucose": (3.3, 6.5)}
# How far a systemic illness moves each number from where that patient sits, as a multiple of their
# own value. Anaemia, a leucocytosis, a low sodium and potassium, a raised creatinine, a low glucose:
# the pattern an unwell ward patient shows, scaled to the patient rather than pasted onto them.
WHEN_SYSTEMICALLY_UNWELL = {"Haemoglobin": 0.78, "White cell count": 1.85, "Sodium": 0.96,
                            "Potassium": 0.82, "Creatinine": 1.75, "Random blood glucose": 0.62}
# What the corpus calls this panel, and what a ward draws it into.
PANEL_NAME = "Admission Screen"
SPECIMEN = "Whole Blood / Serum"
# The illnesses that do this to somebody's blood. Everything else gets the patient's own numbers.
SYSTEMICALLY_UNWELL = re.compile(
    r"sepsis|septic|shock|severe malaria|cerebral malaria|meningitis|meningococc|pneumonia|cholera|"
    r"typhoid|enteric fever|dehydration|gastroenteritis|haemorrhage|hemorrhage|bleeding|burns|"
    r"peritonitis|perforation|ketoacidosis|hyperosmolar|pancreatitis|necrotising|necrotizing|"
    r"pyelonephritis|urosepsis|tetanus|diphtheria|lassa|ebola|anthrax|plague|leptospir|"
    r"tuberculosis|malnutrition|obstruction|pyomyositis|osteomyelitis|empyema|abscess of|liver abscess",
    re.I)
# How finely a value is drawn from its band.
STEPS = 40


def screen_for(patient: Dict[str, Any], event: Dict[str, Any]) -> Dict[str, Any]:
    """The admission screen this patient's blood would show at this visit.

    Args:
        patient: The patient, read for their age and sex.
        event: The visit, read for what it is about and to seed the draw.

    Returns:
        The panel, in the shape the record stores.
    """
    age = float(patient.get("age") or 40.0)
    unwell = bool(SYSTEMICALLY_UNWELL.search(_what_it_is_about(event)))
    key = f"{patient.get('mrn_no')}|{event['metadata'].get('event_index')}"
    metrics = [_metric(parameter, unit, places, age, patient.get("sex"), unwell, key)
               for parameter, unit, _, places in SCREEN]
    return {"panel_name": PANEL_NAME, "specimen": SPECIMEN, "metrics": metrics}


def _what_it_is_about(event: Dict[str, Any]) -> str:
    """The visit's own condition and diagnoses, which decide whether the blood is disturbed."""
    metadata = event.get("metadata") or {}
    return " ; ".join([str(metadata.get("linked_condition") or "")]
                      + [str(entry.get("name") or "") for entry in metadata.get("diagnoses") or []])


def _metric(parameter: str, unit: str, places: int, age: float, sex: Optional[str], unwell: bool,
            key: str) -> Dict[str, Any]:
    """One result of the screen, drawn from this patient's own band."""
    low, high = band_for(parameter, age, sex)
    value = low + (high - low) * _within_the_band(f"{key}|{parameter}")
    if unwell:
        value *= WHEN_SYSTEMICALLY_UNWELL.get(parameter, 1.0)
    written = f"{round(value, places):g} {unit}" if places else f"{round(value):g} {unit}"
    reference = reference_for(parameter, unit, age, sex)
    return {"name": parameter, "observed_value": written, "reference_range": reference,
            "is_abnormal": not _inside(value, band_for(parameter, age, sex))}


def band_for(parameter: str, age: float, sex: Optional[str]) -> Tuple[float, float]:
    """The normal band for one parameter at this age and sex."""
    if parameter == "Creatinine":
        ceiling = ceiling_for("Creatinine", age) or 110.0
        return round(ceiling * 0.55), ceiling
    if age < ADULT_FROM_AGE:
        if parameter == "Haemoglobin":
            return CHILD_HAEMOGLOBIN_BAND
        if parameter in CHILD_BANDS:
            return CHILD_BANDS[parameter]
    if parameter == "Haemoglobin":
        return HAEMOGLOBIN_BANDS.get(str(sex or "").upper()[:1], (12.0, 16.0))
    return next(default for name, _, default, _ in SCREEN if name == parameter)


def reference_for(parameter: str, unit: str, age: float, sex: Optional[str]) -> str:
    """The range the report prints beside one result."""
    if parameter == "Creatinine":
        return written_range("Creatinine", age) or f"60-110 {unit}"
    low, high = band_for(parameter, age, sex)
    return f"{low:g}-{high:g} {unit}"


def _within_the_band(key: str) -> float:
    """Where in its band this patient's value sits, reproducibly from the key."""
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], 16)
    return (digest % (STEPS + 1)) / STEPS


def _inside(value: float, band: Tuple[float, float]) -> bool:
    """Whether a value falls within its band."""
    return band[0] <= value <= band[1]
