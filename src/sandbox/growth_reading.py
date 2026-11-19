"""What the WHO growth tables say about a child's weight, height and BMI, in words a clinician uses.

A z-score is a number; a clinician reads it as a band (stunted, underweight, overweight). The bands are
WHO's: under -2 is moderate and under -3 is severe for weight-for-age, height-for-age and BMI-for-age;
a BMI-for-age above +2 is overweight and above +3 obese under five years, above +1 and +2 from five.
"""

from typing import Dict, Optional

from data.who_growth import Indicator, Reading, read_against_who

MODERATE_Z, SEVERE_Z = -2.0, -3.0
FIVE_YEARS = 5.0
CENTIMETRES_PER_METRE = 100


def _below_the_median(z: float, moderate: str, severe: str, normal: str) -> str:
    """The wasting-side band of a z-score."""
    if z < SEVERE_Z:
        return severe
    return moderate if z < MODERATE_Z else normal


def weight_for_age_band(z: float) -> str:
    """The band of a weight-for-age z-score."""
    if z > -MODERATE_Z:
        return "weight high for age: look at height and BMI before calling it overweight"
    return _below_the_median(z, "underweight", "severely underweight", "weight within the normal range")


def height_for_age_band(z: float) -> str:
    """The band of a height-for-age z-score."""
    return _below_the_median(z, "stunted", "severely stunted", "height within the normal range")


def bmi_for_age_band(z: float, age_years: float) -> str:
    """The band of a BMI-for-age z-score, whose upper cut-offs change at five years."""
    overweight, obese = (2.0, 3.0) if age_years < FIVE_YEARS else (1.0, 2.0)
    if z > obese:
        return "obese"
    if z > overweight:
        return "overweight"
    return _below_the_median(z, "thin", "severely thin", "BMI within the normal range")


def _described(reading: Optional[Reading], band: str, measurement: float, unit: str) -> Dict[str, object]:
    """One indicator's answer, or the plain statement that WHO has no table for this age."""
    if reading is None:
        return {"measurement": measurement, "reading": "not read: WHO publishes no table for this age"}
    return {"measurement": measurement, "unit": unit, "z_score": reading.z_score,
            "percentile": reading.percentile, "who_median": reading.median, "reading": band}


def who_readings(sex: str, age_years: float, weight_kg: float, height_cm: Optional[float]) -> Dict[str, object]:
    """Read a child against the WHO tables.

    Args:
        sex: `M` or `F`.
        age_years: The child's age in years.
        weight_kg: The child's weight.
        height_cm: The child's length or height, which adds height-for-age and BMI-for-age; or `None`.

    Returns:
        A block per indicator: z-score, percentile, the WHO median and a clinical band. Weight-for-age
        is read to ten years, the limit WHO publishes.
    """
    weight = read_against_who(Indicator.WEIGHT_FOR_AGE, sex, age_years, weight_kg)
    answer: Dict[str, object] = {"weight_for_age": _described(
        weight, weight_for_age_band(weight.z_score) if weight else "", weight_kg, "kg")}
    if height_cm is None:
        return answer
    height = read_against_who(Indicator.LENGTH_HEIGHT_FOR_AGE, sex, age_years, height_cm)
    bmi_value = round(weight_kg / (height_cm / CENTIMETRES_PER_METRE) ** 2, 1)
    bmi = read_against_who(Indicator.BMI_FOR_AGE, sex, age_years, bmi_value)
    answer["height_for_age"] = _described(height, height_for_age_band(height.z_score) if height else "", height_cm, "cm")
    answer["bmi_for_age"] = _described(bmi, bmi_for_age_band(bmi.z_score, age_years) if bmi else "", bmi_value, "kg/m2")
    return answer
