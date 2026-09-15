"""
Body size that agrees across a patient's biodata, EMR vital signs and diagnoses.

A patient's biodata weight is their weight today, so it must match the weight measured at
their most recent visit once a child's growth since then is allowed for; a recorded
diagnosis of obesity needs an obese body mass index; and a newly built encounter weighs the
patient as they were then: the nearest measurement in time, or for a child the same growth
centile their biodata puts them on today. Recorded EMR weights are the measured truth when
they vary between visits; when every visit simply repeats the biodata weight they were
copied from it, and a correction to the biodata carries into those copies.
"""

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jobs.common.date_offsets import parse_date_offset_days_ago
from sampling.emr_provenance import is_template_encounter

ADULT_SIZE_MIN_AGE = 16
OBESITY_AGE_MIN = 18
OBESITY_MIN_BMI = 30.0
OBESITY_BMI_TOLERANCE = 1.0
OBESE_BMI_RANGE = (31.0, 36.0)
WEIGHT_MISMATCH_FRACTION = 0.1
ADULT_MEASUREMENT_WINDOW_DAYS = 365
CHILD_MEASUREMENT_WINDOW_DAYS = 90
DAYS_PER_YEAR = 365.25
CM_PER_M = 100
FEMALE_WEIGHT_FACTOR = 0.95
DEFAULT_ADULT_WEIGHT_KG = 62.0
DEFAULT_ADULT_HEIGHT_CM = 165.0
OBESITY_CONDITIONS = frozenset({"Obesity"})
_DECIMALS = 1

RecordedWeight = Tuple[float, float]

# (age in years, median weight in kg, median height in cm), WHO growth references rounded
_MEDIAN_SIZE_BY_AGE: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 3.3, 50), (0.25, 6.0, 61), (0.5, 7.8, 67), (1.0, 9.6, 75), (2.0, 12.2, 87), (3.0, 14.3, 96),
    (5.0, 18.3, 110), (7.0, 22.9, 122), (10.0, 32.0, 138), (12.0, 40.0, 150), (14.0, 50.0, 162), (16.0, 57.0, 168),
)


def median_size(age: float, sex: str) -> Tuple[float, float]:
    """Median weight and height for a child's age and sex, interpolated between reference ages.

    Args:
        age: Age in years (ages past the last reference row use that row).
        sex: 'M' or 'F'.

    Returns:
        (weight in kg, height in cm).
    """
    lower = max((row for row in _MEDIAN_SIZE_BY_AGE if row[0] <= age), key=lambda row: row[0])
    upper = min((row for row in _MEDIAN_SIZE_BY_AGE if row[0] >= age), key=lambda row: row[0], default=lower)
    fraction = (age - lower[0]) / ((upper[0] - lower[0]) or 1.0)
    weight = lower[1] + (upper[1] - lower[1]) * fraction
    height = lower[2] + (upper[2] - lower[2]) * fraction
    return weight * (FEMALE_WEIGHT_FACTOR if sex == "F" else 1.0), height


def recorded_weights(events: Sequence[Dict[str, Any]]) -> List[RecordedWeight]:
    """(days ago, weight in kg) for every genuine encounter with a measured weight, most recent first.

    Args:
        events: The patient's EMR events.

    Returns:
        The measurements.
    """
    measured = [(parse_date_offset_days_ago(event["metadata"]["date_offset"]) or 0.0, float(event["vitals"]["weight_kg"]))
                for event in events
                if not event["metadata"].get("placeholder") and not is_template_encounter(event)
                and (event.get("vitals") or {}).get("weight_kg")]
    return sorted(measured)


def _age_on(patient: Dict[str, Any], days_ago: float) -> float:
    return max(0.0, float(patient["age"]) - days_ago / DAYS_PER_YEAR)


def _growth_factor(patient: Dict[str, Any], days_ago: float) -> float:
    """How much heavier the median child of this sex is today than `days_ago` (1.0 once grown)."""
    now, then = float(patient["age"]), _age_on(patient, days_ago)
    if then >= ADULT_SIZE_MIN_AGE:
        return 1.0
    return median_size(min(now, ADULT_SIZE_MIN_AGE), patient["sex"])[0] / median_size(then, patient["sex"])[0]


def expected_weight_today(patient: Dict[str, Any], weights: Sequence[RecordedWeight]) -> Optional[float]:
    """Today's weight implied by the latest recent measurement, grown forward for a child.

    Args:
        patient: The patient record.
        weights: Recorded weights, most recent first.

    Returns:
        The weight in kg, or `None` without a recent measurement.
    """
    window = ADULT_MEASUREMENT_WINDOW_DAYS if float(patient["age"]) >= ADULT_SIZE_MIN_AGE else CHILD_MEASUREMENT_WINDOW_DAYS
    recent = [(days_ago, weight) for days_ago, weight in weights if days_ago <= window]
    if not recent:
        return None
    days_ago, weight = recent[0]
    return weight * _growth_factor(patient, days_ago)


def body_mass_index(weight_kg: float, height_cm: float) -> float:
    """Body mass index in kg/m².

    Args:
        weight_kg: Weight.
        height_cm: Height.

    Returns:
        The BMI.
    """
    return weight_kg / (height_cm / CM_PER_M) ** 2


def weight_disagrees_with_record(patient: Dict[str, Any], events: Sequence[Dict[str, Any]]) -> bool:
    """Whether the biodata weight differs by more than 10% from the latest recent measurement (growth allowed for).

    Args:
        patient: The patient record.
        events: The patient's EMR events.

    Returns:
        `True` on disagreement.
    """
    expected = expected_weight_today(patient, recorded_weights(events))
    biodata = float(patient["weight_kg"])
    return expected is not None and abs(expected - biodata) > WEIGHT_MISMATCH_FRACTION * biodata


def obesity_without_obese_bmi(patient: Dict[str, Any]) -> bool:
    """Whether an adult carries an obesity diagnosis while their BMI is clearly below the obesity range.

    A BMI within one unit of 30 is accepted: a diagnosed patient who has lost a little weight keeps the diagnosis.

    Args:
        patient: The patient record.

    Returns:
        `True` when the diagnosis and the measurements contradict each other.
    """
    has_obesity = any(condition in OBESITY_CONDITIONS for condition in patient["medical_conditions"])
    is_adult = float(patient["age"]) >= OBESITY_AGE_MIN
    bmi = body_mass_index(float(patient["weight_kg"]), float(patient["height_cm"]))
    return has_obesity and is_adult and bmi < OBESITY_MIN_BMI - OBESITY_BMI_TOLERANCE


OVERWEIGHT_MIN_BMI = 25.0
CHILD_OVERWEIGHT_WEIGHT_RATIO = 1.2
CHILD_OBESE_WEIGHT_RATIO = 1.4


def _adiposity_at_least(patient: Dict[str, Any], adult_bmi: float, child_ratio: float) -> bool:
    age = float(patient["age"])
    if age >= OBESITY_AGE_MIN:
        return body_mass_index(float(patient["weight_kg"]), float(patient["height_cm"])) >= adult_bmi
    return float(patient["weight_kg"]) >= child_ratio * median_size(min(age, ADULT_SIZE_MIN_AGE), patient["sex"])[0]


def is_overweight(patient: Dict[str, Any]) -> bool:
    """Whether the patient is overweight or obese: BMI of 25 or more, or a child at least 20% above median weight for age.

    Args:
        patient: The patient record.

    Returns:
        `True` for excess body weight.
    """
    return _adiposity_at_least(patient, OVERWEIGHT_MIN_BMI, CHILD_OVERWEIGHT_WEIGHT_RATIO)


def is_obese(patient: Dict[str, Any]) -> bool:
    """Whether the patient is obese: BMI within one unit of 30 or above, or a child at least 40% above median weight for age.

    Args:
        patient: The patient record.

    Returns:
        `True` for obesity.
    """
    return _adiposity_at_least(patient, OBESITY_MIN_BMI - OBESITY_BMI_TOLERANCE, CHILD_OBESE_WEIGHT_RATIO)


def reconcile_body_weight(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> List[str]:
    """Bring biodata weight, copied EMR weights and an obesity diagnosis into agreement, in place.

    Args:
        patient: The patient record (updated).
        events: The patient's EMR events (copied weights updated).

    Returns:
        Descriptions of the changes made.
    """
    changes = []
    weights = recorded_weights(events)
    copied = bool(weights) and all(weight == float(patient["weight_kg"]) for _, weight in weights)
    if not copied and weight_disagrees_with_record(patient, events):
        previous, patient["weight_kg"] = patient["weight_kg"], round(expected_weight_today(patient, weights), _DECIMALS)
        changes.append(f"weight_kg {previous} -> {patient['weight_kg']} (latest measured weight)")
    if obesity_without_obese_bmi(patient):
        changes.append(_resolve_unsupported_obesity(patient, events, [] if copied else weights))
    return changes


def _resolve_unsupported_obesity(patient: Dict[str, Any], events: List[Dict[str, Any]], measured: Sequence[RecordedWeight]) -> str:
    """Use the latest obese measurement; with nothing measured, raise the (copied) weight; with only lean measurements, drop the label."""
    obese = [weight for _, weight in measured if body_mass_index(weight, float(patient["height_cm"])) >= OBESITY_MIN_BMI]
    if obese:
        previous, patient["weight_kg"] = patient["weight_kg"], obese[0]
        return f"weight_kg {previous} -> {obese[0]} (latest weight measured in the obesity range)"
    if measured:
        patient["medical_conditions"] = [condition for condition in patient["medical_conditions"] if condition not in OBESITY_CONDITIONS]
        return "removed Obesity: every measured weight is below the obesity range"
    return _raise_to_obese_weight(patient, events)


def _raise_to_obese_weight(patient: Dict[str, Any], events: List[Dict[str, Any]]) -> str:
    low, high = OBESE_BMI_RANGE
    fraction = int(hashlib.sha256(patient["mrn_no"].encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    old_weight = float(patient["weight_kg"])
    new_weight = round((low + (high - low) * fraction) * (float(patient["height_cm"]) / CM_PER_M) ** 2, _DECIMALS)
    patient["weight_kg"] = new_weight
    for event in events:
        if (event.get("vitals") or {}).get("weight_kg") == old_weight:
            event["vitals"]["weight_kg"] = new_weight
    return f"weight_kg {old_weight} -> {new_weight} (recorded obesity)"


def size_on(patient: Dict[str, Any], days_ago: float, weights: Sequence[RecordedWeight]) -> Tuple[float, float]:
    """The patient's weight and height on an earlier date.

    Weight is the nearest measurement in time (within a year, or 90 days for a child); otherwise an adult keeps
    today's biodata weight and a child is placed on the same growth centile as today.

    Args:
        patient: The patient record.
        days_ago: The date of interest.
        weights: Recorded weights.

    Returns:
        (weight in kg, height in cm), rounded to one decimal.
    """
    age = _age_on(patient, days_ago)
    window = ADULT_MEASUREMENT_WINDOW_DAYS if age >= ADULT_SIZE_MIN_AGE else CHILD_MEASUREMENT_WINDOW_DAYS
    nearby = sorted((abs(measured - days_ago), weight) for measured, weight in weights if abs(measured - days_ago) <= window)
    biodata_weight = float(patient.get("weight_kg") or DEFAULT_ADULT_WEIGHT_KG)
    biodata_height = float(patient.get("height_cm") or DEFAULT_ADULT_HEIGHT_CM)
    if age >= ADULT_SIZE_MIN_AGE:
        return round(nearby[0][1] if nearby else biodata_weight, _DECIMALS), round(biodata_height, _DECIMALS)
    today_weight, today_height = median_size(min(float(patient["age"]), ADULT_SIZE_MIN_AGE), patient["sex"])
    then_weight, then_height = median_size(age, patient["sex"])
    weight_centile = float(patient["weight_kg"]) / today_weight if patient.get("weight_kg") else 1.0
    height_centile = float(patient["height_cm"]) / today_height if patient.get("height_cm") else 1.0
    weight = nearby[0][1] if nearby else then_weight * weight_centile
    return round(weight, _DECIMALS), round(then_height * height_centile, _DECIMALS)
