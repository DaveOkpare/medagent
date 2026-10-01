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
# The screen and the other panels of the admission day are one blood draw, so an analyte another of
# them already reports is the same number in both. Drawing it twice gave one admission a haemoglobin
# of 14.5 on its screen and 9.4 on its full blood count, from blood taken the same morning.
ADMISSION_DAY = 1
ALSO_WRITTEN = {
    "Haemoglobin": ("haemoglobin", "hemoglobin", "hb"),
    "White cell count": ("white cell count", "white blood cell count", "total white cell count",
                         "wbc", "wcc", "leucocyte count", "leukocyte count"),
    "Sodium": ("sodium", "serum sodium", "na", "na+"),
    "Potassium": ("potassium", "serum potassium", "k", "k+"),
    "Creatinine": ("creatinine", "serum creatinine", "cr"),
    "Random blood glucose": ("random blood glucose", "random glucose", "blood glucose",
                             "plasma glucose", "glucose", "rbg"),
}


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
    drawn_already = reported_on_the_admission_day(event)
    metrics = [drawn_already.get(parameter)
               or _metric(parameter, unit, places, age, patient.get("sex"), unwell, key)
               for parameter, unit, _, places in SCREEN]
    return {"panel_name": PANEL_NAME, "specimen": SPECIMEN, "metrics": metrics}


def reported_on_the_admission_day(event: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The screen's own analytes that another panel of the admission day already reports.

    Args:
        event: The visit, read for the panels it holds.

    Returns:
        Screen parameter name to the result that panel records, named as the screen names it.
    """
    found: Dict[str, Dict[str, Any]] = {}
    for panel in event.get("lab_results") or []:
        if PANEL_NAME in str(panel.get("panel_name") or ""):
            continue
        if panel.get("day") not in (None, ADMISSION_DAY):
            continue
        for metric in panel.get("metrics") or []:
            parameter = _screen_parameter_for(str(metric.get("name") or ""))
            if parameter and parameter not in found:
                found[parameter] = {**metric, "name": parameter}
    return found


def _screen_parameter_for(written: str) -> Optional[str]:
    """Which of the screen's analytes a panel's own name for a result is, if any."""
    folded = written.strip().lower()
    return next((parameter for parameter, aliases in ALSO_WRITTEN.items() if folded in aliases), None)


def _what_it_is_about(event: Dict[str, Any]) -> str:
    """The visit's own condition and diagnoses, which decide whether the blood is disturbed."""
    metadata = event.get("metadata") or {}
    return " ; ".join([str(metadata.get("linked_condition") or "")]
                      + [str(entry.get("name") or "") for entry in metadata.get("diagnoses") or []])


def _metric(parameter: str, unit: str, places: int, age: float, sex: Optional[str], unwell: bool,
            key: str) -> Dict[str, Any]:
    """One result of the screen, drawn from this patient's own band."""
    band = band_for(parameter, age, sex)
    low, high = band
    value = low + (high - low) * _within_the_band(f"{key}|{parameter}")
    if unwell:
        value *= WHEN_SYSTEMICALLY_UNWELL.get(parameter, 1.0)
    # The flag reads the number the report prints, not the draw behind it. A potassium drawn at 3.4999
    # prints as 3.5, which is inside a 3.5-5.1 range, and a flag that disagreed with the number beside
    # it was set abnormal here and normal again by the pass that reconciles the two, every run.
    rounded = round(value, places) if places else round(value)
    return {"name": parameter, "observed_value": f"{rounded:g} {unit}",
            "reference_range": reference_for(parameter, unit, age, sex),
            "is_abnormal": not _inside(rounded, band)}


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
