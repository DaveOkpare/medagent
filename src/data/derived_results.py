"""The results a laboratory report's own numbers determine.

Most of a panel is independent measurement. A red cell distribution width, a chloride, a lactate is
what the analyser read, and no arithmetic gives it -- filling one in would mean choosing a plausible
number, which is the same thing as drawing it from a template.

A few parameters are not measured at all. The red cell indices are ratios of the values above them, a
bicarbonate follows from the pH and the carbon dioxide, an estimated filtration rate follows from the
creatinine by a published equation. Those can be completed without choosing anything, and this is
where that is done.

Reference ranges are the ones this corpus already writes for each parameter, so a derived result reads
like the measured ones beside it.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from data.lab_values import outside_range
from data.paediatric_reference import ADULT_FROM_AGE
from data.paediatric_reference import filtration_rate as schwartz_rate

# Henderson-Hasselbalch, with the carbon dioxide in mmHg: HCO3 = 0.0301 x pCO2 x 10^(pH - 6.1).
CARBONIC_ACID_FACTOR = 0.0301
CARBONIC_ACID_PKA = 6.1
# A blood gas reports its carbon dioxide in either unit, and this corpus uses both: a thousand
# readings in millimetres of mercury and a hundred and twenty-five in kilopascals. The equation wants
# millimetres, so a reading in kilopascals is converted before it reaches one. Feeding kilopascals in
# unconverted divides the bicarbonate by this factor, which is how a hundred and twenty-seven
# readings came to say 1.6 mmol/L -- a figure no living patient has.
MMHG_PER_KILOPASCAL = 7.50062
A_KILOPASCAL = "kpa"
# Van Slyke, as the base excess is usually written: 0.9287 x (HCO3 - 24.4 + 14.83 x (pH - 7.4)).
VAN_SLYKE_SCALE = 0.9287
NORMAL_BICARBONATE = 24.4
VAN_SLYKE_PH_WEIGHT = 14.83
NORMAL_PH = 7.4
# CKD-EPI 2021, the race-free equation, with the creatinine in mg/dL.
CKD_EPI_SCALE = 142.0
CKD_EPI_AGE_FACTOR = 0.9938
CKD_EPI_FEMALE_FACTOR = 1.012
CKD_EPI_UPPER_EXPONENT = -1.200
CKD_EPI_BY_SEX = {"F": (0.7, -0.241), "M": (0.9, -0.302)}
MICROMOLES_PER_MG_PER_DL = 88.4
# A ratio of two values in different scales: a haematocrit in per cent over a red cell count per litre.
INDEX_SCALE = 10.0
CONCENTRATION_SCALE = 100.0


@dataclass(frozen=True)
class Derivation:
    """One result that a report's other numbers determine.

    Args:
        needs: The parameters it is computed from, in the order `compute` reads them.
        compute: The computation, in the canonical units of the parameters it needs.
        unit: The unit the result is written in.
        reference_range: The range this corpus writes for the parameter.
    """

    needs: Tuple[str, ...]
    compute: Callable[..., float]
    unit: str
    reference_range: str


def as_millimetres_of_mercury(carbon_dioxide: float, unit: str) -> float:
    """One carbon dioxide tension in the unit the Henderson-Hasselbalch equation wants.

    Args:
        carbon_dioxide: The tension as the report prints it.
        unit: What the report calls it.

    Returns:
        The tension in millimetres of mercury.
    """
    return (carbon_dioxide * MMHG_PER_KILOPASCAL
            if A_KILOPASCAL in unit.lower() else carbon_dioxide)


def _bicarbonate(acidity: float, carbon_dioxide: float) -> float:
    """The bicarbonate a pH and a carbon dioxide tension in mmHg imply, in mmol/L."""
    return CARBONIC_ACID_FACTOR * carbon_dioxide * 10 ** (acidity - CARBONIC_ACID_PKA)


def _base_excess(acidity: float, carbon_dioxide: float) -> float:
    """The base excess a pH and a carbon dioxide tension imply, in mmol/L."""
    return VAN_SLYKE_SCALE * (_bicarbonate(acidity, carbon_dioxide) - NORMAL_BICARBONATE
                              + VAN_SLYKE_PH_WEIGHT * (acidity - NORMAL_PH))


DERIVATIONS: Dict[str, Dict[str, Derivation]] = {
    "Full Blood Count": {
        "Mean Cell Volume": Derivation(
            ("Haematocrit", "Red Blood Cell Count"),
            lambda packed, cells: INDEX_SCALE * packed / cells, "fL", "80-100 fL"),
        "Mean Cell Haemoglobin": Derivation(
            ("Haemoglobin", "Red Blood Cell Count"),
            lambda haemoglobin, cells: INDEX_SCALE * haemoglobin / cells, "pg", "27-33 pg"),
        "Mean Cell Haemoglobin Concentration": Derivation(
            ("Haemoglobin", "Haematocrit"),
            lambda haemoglobin, packed: CONCENTRATION_SCALE * haemoglobin / packed, "g/dL", "32-36 g/dL"),
    },
    "Fasting Lipid Profile": {
        "Non-HDL Cholesterol": Derivation(
            ("Total Cholesterol", "High-Density Lipoprotein Cholesterol"),
            lambda total, good: total - good, "mmol/L", "<3.4 mmol/L"),
    },
    "Arterial Blood Gas": {
        "Bicarbonate": Derivation(("pH", "Partial Pressure of Carbon Dioxide"), _bicarbonate,
                                  "mmol/L", "22-26 mmol/L"),
        "Base Excess": Derivation(("pH", "Partial Pressure of Carbon Dioxide"), _base_excess,
                                  "mmol/L", "-2 to +2 mmol/L"),
    },
}
# A parameter whose derivation needs the patient as well as the report.
FILTRATION_RATE = "Estimated Glomerular Filtration Rate"
ELECTROLYTES_PANEL = "Electrolytes and Renal Function"
BLOOD_GAS_PANEL = "Arterial Blood Gas"
OXYGEN_SATURATION = "Oxygen Saturation"
OXYGEN_SATURATION_UNIT = "%"
OXYGEN_SATURATION_RANGE = "95-100 %"
FILTRATION_RANGE = ">90 mL/min/1.73m2"
FILTRATION_UNIT = "mL/min/1.73m2"
PLACES = {"fL": 0, "pg": 1, "g/dL": 1, "mmol/L": 1, FILTRATION_UNIT: 0}


def filtration_rate(creatinine: float, age: float, sex: str) -> Optional[float]:
    """The estimated glomerular filtration rate CKD-EPI 2021 gives, or `None` when it cannot be read.

    Args:
        creatinine: Serum creatinine in micromoles per litre.
        age: The patient's age in years on the day of the visit.
        sex: `F` or `M`.

    Returns:
        The rate in mL/min/1.73m2.
    """
    constants = CKD_EPI_BY_SEX.get(str(sex or "").upper()[:1])
    if constants is None or creatinine <= 0 or age <= 0:
        return None
    limit, exponent = constants
    ratio = (creatinine / MICROMOLES_PER_MG_PER_DL) / limit
    rate = (CKD_EPI_SCALE * min(ratio, 1.0) ** exponent * max(ratio, 1.0) ** CKD_EPI_UPPER_EXPONENT
            * CKD_EPI_AGE_FACTOR ** age)
    return rate * CKD_EPI_FEMALE_FACTOR if str(sex).upper().startswith("F") else rate


def _written(parameter: str, value: float, unit: str, reference_range: str) -> Dict[str, Any]:
    """One derived result, written the way the measured ones beside it are.

    Args:
        parameter: The canonical parameter name.
        value: The computed value, in `unit`.
        unit: The unit to write it in.
        reference_range: The range this corpus writes for the parameter.

    Returns:
        The metric, flagged against its own range like every other result.
    """
    places = PLACES.get(unit, 1)
    written = f"{round(value):d} {unit}" if places == 0 else f"{round(value, places)} {unit}"
    return {"name": parameter, "observed_value": written, "reference_range": reference_range,
            "is_abnormal": bool(outside_range(written, reference_range))}


def derivable(panel: str, held: Dict[str, float], patient: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Every result this report's own numbers determine that it does not already carry.

    Args:
        panel: The canonical panel name.
        held: The parameters the report carries, in their canonical units.
        patient: The patient, read for the age and sex an estimated filtration rate needs.

    Yields:
        One metric per derivable parameter, ready to append to the report.
    """
    for metric in _determined(panel, held, patient):
        if metric["name"] not in held:
            yield metric


def recomputed(panel: str, held: Dict[str, float], patient: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Every derived result this report already carries, computed again from the numbers above it.

    A report whose measured values have been restated carries indices that no longer follow from
    them, so the ones arithmetic determines are computed afresh rather than left as they were.

    Args:
        panel: The canonical panel name.
        held: The parameters the report carries, in their canonical units.
        patient: The patient, read for the age and sex an estimated filtration rate needs.

    Returns:
        Canonical parameter name to the metric it should now read as.
    """
    return {metric["name"]: metric for metric in _determined(panel, held, patient)
            if metric["name"] in held}


def derived_parameters(panel: str) -> Tuple[str, ...]:
    """The parameters of a panel that arithmetic determines rather than an analyser measures."""
    determined = tuple(DERIVATIONS.get(panel, {}))
    return determined + (FILTRATION_RATE,) if panel == ELECTROLYTES_PANEL else determined


def measured_elsewhere(panel: str, held: Dict[str, float],
                       observations: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """A result the encounter records outside the panel that the panel itself reports.

    A blood gas reports the oxygen saturation it measured, and the encounter's observations already
    record that saturation. Taking it from there is reading the record rather than choosing a number,
    which is what separates this from filling a gap with a plausible value.

    Args:
        panel: The canonical panel name.
        held: The parameters the report carries, in their canonical units.
        observations: The encounter's recorded vital signs.

    Yields:
        One metric per result the encounter measured and the report left out.
    """
    saturation = observations.get("oxygen_saturation_pct")
    if panel == BLOOD_GAS_PANEL and OXYGEN_SATURATION not in held and saturation is not None:
        yield _written(OXYGEN_SATURATION, float(saturation), OXYGEN_SATURATION_UNIT,
                       OXYGEN_SATURATION_RANGE)


def _determined(panel: str, held: Dict[str, float], patient: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Every result this report's own numbers determine, whether or not it already carries it."""
    for parameter, derivation in DERIVATIONS.get(panel, {}).items():
        if all(needed in held for needed in derivation.needs):
            yield _written(parameter, derivation.compute(*(held[needed] for needed in derivation.needs)),
                           derivation.unit, derivation.reference_range)
    if panel == ELECTROLYTES_PANEL and "Creatinine" in held:
        rate = _filtration_for(held["Creatinine"], patient)
        if rate is not None:
            yield _written(FILTRATION_RATE, rate, FILTRATION_UNIT, FILTRATION_RANGE)


def _filtration_for(creatinine: float, patient: Dict[str, Any]) -> Optional[float]:
    """The filtration rate by the equation this patient's age calls for.

    CKD-EPI is derived in adults and is not used in children, who are estimated by Schwartz's bedside
    equation from their height. Using the adult equation on a child gives a number no paediatrician
    would recognise, so the age decides which one answers.

    Args:
        creatinine: Serum creatinine in micromoles per litre.
        patient: The patient, read for age, sex and height.

    Returns:
        The rate in mL/min/1.73m2, or `None` where it cannot be worked out.
    """
    age = float(patient.get("age") or 0)
    if 0 < age < ADULT_FROM_AGE:
        return schwartz_rate(creatinine, float(patient.get("height_cm") or 0))
    return filtration_rate(creatinine, age, patient.get("sex") or "")
