"""Read a child's weight, height or BMI against the WHO growth tables.

The tables are the WHO Child Growth Standards (0 to 5 years) and Growth Reference (5 to 19 years), held
as the LMS parameters of each age and sex in `who_growth_lms.json` (built by `jobs/fetch_who_growth_tables.py`).
A measurement `y` becomes a z-score with `L` (the Box-Cox power), `M` (the median) and `S` (the coefficient
of variation): `z = ((y / M) ** L - 1) / (L * S)`, or `ln(y / M) / S` when `L` is zero. The percentile is
the normal distribution's at that z.

Beyond three standard deviations the z-score of a weight or a BMI is not read off the curve, which is
stretched there by the skew, so WHO restricts it: past `z = 3` the distance above the 3 SD value is
measured in units of the gap between the 2 SD and 3 SD values, and the same below. A height is not
restricted. WHO publishes weight-for-age to ten years only, so an older child's weight has no reading here.
"""

import math
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from data.corpus_files import read

TABLES_FILE = Path(__file__).resolve().parent / "who_growth_lms.json"
MONTHS_PER_YEAR = 12
# Where a z-score stops being read off the curve and starts being read in the units of the tail.
RESTRICTED_FROM_Z = 3.0
INNER_TAIL_Z = 2.0
THE_SEX_TABLE = {"M": "boys", "F": "girls"}


class Indicator(StrEnum):
    """What is measured, as the table file names it."""

    WEIGHT_FOR_AGE = "weight_for_age"
    LENGTH_HEIGHT_FOR_AGE = "length_height_for_age"
    BMI_FOR_AGE = "bmi_for_age"


class Reading(NamedTuple):
    """One measurement read against its table.

    Attributes:
        z_score: Standard deviations from the median for the child's age and sex.
        percentile: The share of the reference population below this measurement, 0 to 100.
        median: The median at this age and sex, in the measurement's unit.
    """

    z_score: float
    percentile: float
    median: float


@lru_cache(maxsize=1)
def _tables() -> Dict[str, Dict[str, List[List[float]]]]:
    """Every table, read once."""
    return read(TABLES_FILE)["tables"]


def _lms_at(rows: List[List[float]], age_months: float) -> Optional[tuple]:
    """The `(L, M, S)` at an age, interpolated between whole months, or `None` outside the table."""
    first, last = rows[0][0], rows[-1][0]
    if not first <= age_months <= last:
        return None
    below = min(int(age_months), int(last) - 1)
    lower, upper = rows[int(below - first)], rows[int(below - first) + 1]
    share = age_months - lower[0]
    return tuple(low + (high - low) * share for low, high in zip(lower[1:], upper[1:]))


def _value_at(z: float, shape: float, median: float, spread: float) -> float:
    """The measurement that lies `z` standard deviations from the median."""
    if shape == 0:
        return median * math.exp(spread * z)
    return median * (1 + shape * spread * z) ** (1 / shape)


def _restricted_z(measurement: float, z: float, lms: tuple) -> float:
    """A weight's or BMI's z-score past three standard deviations, WHO's way."""
    shape, median, spread = lms
    outer = _value_at(math.copysign(RESTRICTED_FROM_Z, z), shape, median, spread)
    inner = _value_at(math.copysign(INNER_TAIL_Z, z), shape, median, spread)
    return math.copysign(RESTRICTED_FROM_Z, z) + (measurement - outer) / abs(outer - inner)


def z_score_of(measurement: float, lms: tuple, restricted: bool) -> float:
    """The z-score of a measurement against one age's `(L, M, S)`.

    Args:
        measurement: Kilograms, centimetres or kg/m2, matching the table.
        lms: The table's `(L, M, S)` at the child's age.
        restricted: Whether WHO's tail restriction applies, as it does to a weight and a BMI.
    """
    shape, median, spread = lms
    z = (math.log(measurement / median) / spread if shape == 0
         else ((measurement / median) ** shape - 1) / (shape * spread))
    return _restricted_z(measurement, z, lms) if restricted and abs(z) > RESTRICTED_FROM_Z else z


def percentile_of(z: float) -> float:
    """The percentile a z-score stands at, 0 to 100."""
    return 50 * math.erfc(-z / math.sqrt(2))


def read_against_who(indicator: Indicator, sex: str, age_years: float, measurement: float) -> Optional[Reading]:
    """Read a measurement against the WHO table for the child's sex and age.

    Args:
        indicator: What was measured.
        sex: `M` or `F`.
        age_years: The child's age in years, from birth to nineteen.
        measurement: Kilograms, centimetres or kg/m2, matching the indicator.

    Returns:
        The z-score, percentile and median, or `None` where WHO publishes no table for this age.

    Raises:
        ValueError: If the sex is not `M` or `F`.
    """
    if sex not in THE_SEX_TABLE:
        msg = f"Sex must be 'M' or 'F', not {sex!r}"
        raise ValueError(msg)
    lms = _lms_at(_tables()[indicator.value][THE_SEX_TABLE[sex]], age_years * MONTHS_PER_YEAR)
    if lms is None:
        return None
    restricted = indicator is not Indicator.LENGTH_HEIGHT_FOR_AGE
    z = z_score_of(measurement, lms, restricted)
    return Reading(z_score=round(z, 2), percentile=round(percentile_of(z), 1), median=round(lms[1], 2))
