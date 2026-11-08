"""The reference ranges a child's blood is judged against, and the child's own filtration equation.

A creatinine of 486 micromoles is end-stage kidney failure in an adult and arithmetically impossible in
a toddler: a three-year-old's kidneys clear a smaller body, so their whole range sits lower. Judging a
child's result against an adult range does not merely mislabel it -- it puts a number in the record
that the child's own physiology could not produce.

Each range here is the upper limit of normal for the age band, and the filtration rate is Schwartz's
bedside equation, which is what paediatrics uses where CKD-EPI is for adults only.
"""

import re
from typing import Dict, Optional, Tuple

# Upper limit of normal by age, in the unit the corpus records: (youngest age the band covers, limit).
# Creatinine rises with muscle mass through childhood, which is why the bands climb towards the adult
# figure rather than scaling with weight.
CREATININE_CEILING_UMOL = ((10.0, 65.0), (7.0, 55.0), (4.0, 45.0), (1.0, 40.0), (0.0, 35.0))
UREA_CEILING_MMOL = ((10.0, 7.0), (0.0, 6.5))
ADULT_CREATININE_CEILING_UMOL = 106.0
ADULT_UREA_CEILING_MMOL = 7.8
# A result inside the adult range was chosen as a normal adult result, and in a child it may be mildly
# raised -- which the child's own range now says. Only a result the adult range itself called abnormal
# was reached by scaling up from the adult scale, and only that is scaled back down.
# The age from which the adult range is the right one.
ADULT_FROM_AGE = 12.0
# Schwartz's bedside equation: eGFR = 36.5 x height in cm / creatinine in micromoles per litre.
SCHWARTZ_CONSTANT = 36.5
# What a healthy child's filtration rate is reported against.
FILTRATION_CEILING = 90.0


def ceiling_for(parameter: str, age: float) -> Optional[float]:
    """The upper limit of normal for one parameter at one age, or `None` where none is set here.

    Args:
        parameter: The canonical parameter name.
        age: The patient's age in years on the day of the visit.

    Returns:
        The upper limit, in the unit the corpus records the parameter in.
    """
    bands = {"Creatinine": CREATININE_CEILING_UMOL, "Urea": UREA_CEILING_MMOL}.get(parameter)
    if bands is None:
        return None
    if age >= ADULT_FROM_AGE:
        return {"Creatinine": ADULT_CREATININE_CEILING_UMOL, "Urea": ADULT_UREA_CEILING_MMOL}[parameter]
    return next(limit for youngest, limit in bands if age >= youngest)


def as_far_outside(value: float, parameter: str, age: float) -> Optional[float]:
    """The same result as far outside a child's range as it was outside an adult's.

    A creatinine five times the adult limit is a kidney injury; five times a toddler's limit is the
    same kidney injury in a toddler. Keeping the multiple keeps what the visit was about while putting
    the number where the child's own physiology can reach.

    Args:
        value: The result as recorded against the adult range.
        parameter: The canonical parameter name.
        age: The patient's age in years.

    Returns:
        The result judged against the child's own range.
    """
    adult = {"Creatinine": ADULT_CREATININE_CEILING_UMOL, "Urea": ADULT_UREA_CEILING_MMOL}.get(parameter)
    child = ceiling_for(parameter, age)
    if adult is None or child is None or not adult:
        return None
    return value * child / adult


def was_chosen_on_the_adult_scale(value: float, parameter: str, age: float) -> bool:
    """Whether a child's result is a number only the adult scale reaches.

    A creatinine of thirty-five in a toddler is a normal creatinine printed against the wrong range,
    and sixty is a mildly raised one that the child's own range reports properly; moving either would
    invent or erase an abnormality. A creatinine of one hundred and eighty-eight is a number no
    toddler's kidneys produce, and it is there because the whole panel was scaled up for an adult.
    What separates them is the top of the adult range: a result the adult range itself called normal
    was chosen on a scale a child can reach.

    Args:
        value: The result as recorded.
        parameter: The canonical parameter name.
        age: The patient's age in years.

    Returns:
        Whether the number itself belongs to the adult scale.
    """
    adult = {"Creatinine": ADULT_CREATININE_CEILING_UMOL, "Urea": ADULT_UREA_CEILING_MMOL}.get(parameter)
    return bool(adult and value > adult)


# The sex-averaged median weight a child of each age is, in kilograms. A child's weight is read
# against this rather than in kilograms: half a kilogram in a month is ordinary growth for an infant
# and a fifth of the body for a seven-year-old.
MEDIAN_WEIGHT_BY_AGE: Tuple[Tuple[float, float], ...] = (
    (0.0, 3.3), (0.083, 4.3), (0.167, 5.3), (0.25, 6.1), (0.333, 6.7), (0.5, 7.6), (0.75, 8.7),
    (1.0, 9.4), (1.5, 10.7), (2.0, 12.0), (3.0, 14.1), (4.0, 16.1), (5.0, 18.1), (6.0, 20.5),
    (7.0, 22.9), (8.0, 25.5), (9.0, 28.5), (10.0, 32.0), (11.0, 36.0), (12.0, 40.5), (13.0, 45.5),
    (14.0, 50.0), (15.0, 53.5), (16.0, 56.5), (17.0, 58.5), (18.0, 60.0),
)


def median_weight_kg(age: float) -> float:
    """The median weight a child of this age is, interpolated between the table's ages.

    Args:
        age: Age in years.

    Returns:
        The median weight in kilograms, held to the table's ends outside it.
    """
    if age <= MEDIAN_WEIGHT_BY_AGE[0][0]:
        return MEDIAN_WEIGHT_BY_AGE[0][1]
    for (younger, lighter), (older, heavier) in zip(MEDIAN_WEIGHT_BY_AGE, MEDIAN_WEIGHT_BY_AGE[1:]):
        if age <= older:
            return lighter + (heavier - lighter) * (age - younger) / (older - younger)
    return MEDIAN_WEIGHT_BY_AGE[-1][1]


def filtration_rate(creatinine_umol: float, height_cm: float) -> Optional[float]:
    """The filtration rate Schwartz's bedside equation gives for a child.

    Args:
        creatinine_umol: Serum creatinine in micromoles per litre.
        height_cm: The child's height.

    Returns:
        The rate in mL/min/1.73m2.
    """
    if creatinine_umol <= 0 or height_cm <= 0:
        return None
    return SCHWARTZ_CONSTANT * height_cm / creatinine_umol


def written_range(parameter: str, age: float) -> Optional[str]:
    """The reference range a child's report should print for one parameter."""
    ceiling = ceiling_for(parameter, age)
    if ceiling is None:
        return None
    floors: Dict[str, Tuple[float, str]] = {"Creatinine": (0.4, "umol/L"), "Urea": (0.35, "mmol/L")}
    share, unit = floors[parameter]
    return f"{round(ceiling * share):g}-{ceiling:g} {unit}"


# A record that dates its own birth before term, by the gestation it states or by the chapter of
# codes for it.
IT_STATES_A_PRETERM_BIRTH = re.compile(r"born at (?:2\d|3[0-6])\s*weeks|\bP07\.\d", re.I)
A_PRETERM_FIRST_YEAR_IS_UNDER = 1.0
# A preterm infant is read on the curve for their corrected age, so through that first year they
# sit well below the curve a term-born child is read on: a 33-week birth at 1.8 kg is near the
# third centile at 37 weeks corrected and barely half the term median for one month. The body mass
# index follows it down, because a 33-week newborn is about 1.8 kg over 43 cm.
WHAT_A_PRETERM_FIRST_YEAR_ALLOWS = 0.45
A_PRETERM_INDEX_FLOOR = 9.0


def states_a_preterm_birth(age: float, written: str) -> bool:
    """Whether a child's own record dates their birth before term, inside their first year.

    Args:
        age: The patient's age in years.
        written: The patient's profile and chart serialised together, which the gestation or the
            code for a preterm birth appears somewhere in.

    Returns:
        `True` where the term growth curve is the wrong curve to read that child on.
    """
    return age < A_PRETERM_FIRST_YEAR_IS_UNDER and bool(IT_STATES_A_PRETERM_BIRTH.search(written))
