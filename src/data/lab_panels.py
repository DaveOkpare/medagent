"""What a laboratory panel reports, and the arithmetic that holds between its own numbers.

A panel is one test, and an analyser that runs it reports everything it measures. A full blood count
that carries only a haemoglobin, a white count and a platelet count is not a full blood count; it is
three of the fourteen things the machine printed. This is the list of what each panel reports, so a
record can be asked for a complete one and then checked for it.

The relationships matter as much as the list. A haematocrit is about three times the haemoglobin, a
differential adds to a hundred per cent, and the red-cell indices are ratios of the values above
them. Numbers that ignore those are a panel assembled parameter by parameter rather than measured
from one sample, and no reader would believe it.
"""

from dataclasses import dataclass
from functools import cache
from typing import Dict, Optional, Tuple

from data.clinical_text import as_name, folded, spellings_of

# Every parameter a panel reports, under the name the corpus records it by. A panel absent from here
# measures one thing -- a random glucose, a C-reactive protein, a rapid antigen -- and is complete as
# soon as it has that.
PANEL_PARAMETERS: Dict[str, Tuple[str, ...]] = {
    "Full Blood Count": (
        "Haemoglobin", "Haematocrit", "Red Blood Cell Count", "Mean Cell Volume",
        "Mean Cell Haemoglobin", "Mean Cell Haemoglobin Concentration", "Red Cell Distribution Width",
        "White Blood Cell Count", "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils",
        "Basophils", "Platelet Count",
    ),
    "Electrolytes and Renal Function": (
        "Sodium", "Potassium", "Chloride", "Bicarbonate", "Urea", "Creatinine",
        "Estimated Glomerular Filtration Rate",
    ),
    "Liver Function Tests": (
        "Total Bilirubin", "Direct Bilirubin", "Alanine Aminotransferase", "Aspartate Aminotransferase",
        "Alkaline Phosphatase", "Gamma-Glutamyl Transferase", "Total Protein", "Albumin",
    ),
    "Fasting Lipid Profile": (
        "Total Cholesterol", "Low-Density Lipoprotein Cholesterol", "High-Density Lipoprotein Cholesterol",
        "Triglycerides", "Non-HDL Cholesterol",
    ),
    "Arterial Blood Gas": (
        "pH", "Partial Pressure of Carbon Dioxide", "Partial Pressure of Oxygen", "Bicarbonate",
        "Base Excess", "Lactate", "Oxygen Saturation",
    ),
    "Urinalysis (Dipstick)": (
        "Protein", "Glucose", "Ketones", "Blood", "Leucocyte Esterase", "Nitrites", "pH",
        "Specific Gravity",
    ),
    "Coagulation Screen": ("Prothrombin Time", "International Normalised Ratio",
                           "Activated Partial Thromboplastin Time", "Fibrinogen"),
    "Thyroid Function Tests": ("Thyroid Stimulating Hormone", "Free Thyroxine", "Free Triiodothyronine"),
}

# How else the corpus writes a parameter, so a panel already carrying it is not asked for it twice.
# Matched against the recorded name with everything but the letters and digits folded away.
PARAMETER_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Haemoglobin": ("hemoglobin", "hb", "hgb", "haemoglobin hb", "hemoglobin hb"),
    "Haematocrit": ("hematocrit", "hct", "pcv", "packed cell volume"),
    "Red Blood Cell Count": ("rbc", "red cell count", "red blood cells", "erythrocyte count"),
    "Mean Cell Volume": ("mcv", "mean corpuscular volume"),
    "Mean Cell Haemoglobin": ("mch", "mean corpuscular hemoglobin", "mean corpuscular haemoglobin"),
    "Mean Cell Haemoglobin Concentration": ("mchc", "mean corpuscular hemoglobin concentration"),
    "Red Cell Distribution Width": ("rdw",),
    "White Blood Cell Count": ("wbc", "white cell count", "white blood cells", "leucocyte count",
                               "total white cell count", "white cells"),
    "Neutrophils": ("neutrophil", "absolute neutrophil count", "anc", "neutrophil count"),
    "Lymphocytes": ("lymphocyte", "lymphocyte count"),
    "Monocytes": ("monocyte", "monocyte count"),
    "Eosinophils": ("eosinophil", "eosinophil count"),
    "Basophils": ("basophil", "basophil count"),
    "Platelet Count": ("platelets", "plt", "platelet"),
    "Sodium": ("na", "serum sodium"),
    "Potassium": ("k", "serum potassium"),
    "Chloride": ("cl", "serum chloride"),
    "Bicarbonate": ("hco3", "serum bicarbonate", "total co2", "co2"),
    "Urea": ("blood urea nitrogen bun", "bun", "urea bun", "serum urea", "blood urea nitrogen"),
    "Creatinine": ("serum creatinine", "cr"),
    "Estimated Glomerular Filtration Rate": ("egfr", "gfr", "estimated gfr"),
    "Total Bilirubin": ("bilirubin total", "bilirubin", "serum bilirubin", "t bilirubin"),
    "Direct Bilirubin": ("conjugated bilirubin", "bilirubin direct"),
    "Alanine Aminotransferase": ("alt", "alt sgpt", "sgpt", "alanine aminotransferase alt"),
    "Aspartate Aminotransferase": ("ast", "ast sgot", "sgot", "aspartate aminotransferase ast"),
    "Alkaline Phosphatase": ("alp", "alkaline phosphatase alp"),
    "Gamma-Glutamyl Transferase": ("ggt", "gamma gt", "gamma glutamyl transpeptidase"),
    "Total Protein": ("serum total protein", "protein total"),
    "Albumin": ("serum albumin",),
    "Total Cholesterol": ("cholesterol", "cholesterol total"),
    "Low-Density Lipoprotein Cholesterol": ("ldl", "ldl cholesterol", "ldl c"),
    "High-Density Lipoprotein Cholesterol": ("hdl", "hdl cholesterol", "hdl c"),
    "Triglycerides": ("tg", "triglyceride"),
    "Non-HDL Cholesterol": ("non hdl", "non hdl c"),
    "pH": ("blood ph", "urine ph"),
    "Partial Pressure of Carbon Dioxide": ("pco2", "paco2", "pa co2"),
    "Partial Pressure of Oxygen": ("po2", "pao2", "pa o2"),
    "Base Excess": ("be", "standard base excess", "sbe"),
    "Lactate": ("serum lactate", "blood lactate"),
    "Oxygen Saturation": ("sao2", "o2 saturation", "spo2"),
    "Leucocyte Esterase": ("leucocytes", "leukocytes", "leukocyte esterase", "wbc esterase"),
    "Nitrites": ("nitrite",),
    "Specific Gravity": ("sg",),
    "Ketones": ("ketone", "acetone"),
    "Prothrombin Time": ("pt", "prothrombin"),
    "International Normalised Ratio": ("inr", "international normalized ratio"),
    "Activated Partial Thromboplastin Time": ("aptt", "ptt", "appt"),
    "Thyroid Stimulating Hormone": ("tsh", "thyrotropin"),
    "Free Thyroxine": ("free t4", "ft4", "t4 free", "thyroxine"),
    "Free Triiodothyronine": ("free t3", "ft3", "t3 free", "triiodothyronine"),
}


@dataclass(frozen=True)
class Relationship:
    """One arithmetic fact that has to hold between a panel's own numbers.

    Args:
        parameters: The parameters it relates, in the order `holds` reads them.
        holds: Whether the numbers are consistent.
        says: How to describe the fact when they are not.
    """

    parameters: Tuple[str, ...]
    holds: object
    says: str


def _near(value: float, expected: float, tolerance: float) -> bool:
    """Whether a value is within a relative tolerance of what the others imply."""
    return expected != 0 and abs(value - expected) / abs(expected) <= tolerance


DIFFERENTIAL = ("Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils")
# A differential read off a hundred cells adds to a hundred. Three points of slack covers the rounding
# a report does to whole per cents.
DIFFERENTIAL_SLACK = 3.0
# A haematocrit runs about three times the haemoglobin in g/dL. The rule is a rule of thumb, so the
# tolerance is wide enough not to fault a real pair.
HAEMATOCRIT_MULTIPLE = 3.0
INDEX_TOLERANCE = 0.15
# Absolute counts add to the white cell count rather than to a hundred, and they are each rounded, so
# the sum is checked less tightly than a percentage is.
COUNT_TOLERANCE = 0.2

# The unit each parameter's relationships are written in, and the other unit the corpus records it in.
# A rule comparing a haematocrit with a haemoglobin means nothing until the two agree about units.
OTHER_UNITS: Dict[str, Tuple[str, float]] = {
    "Haemoglobin": ("g/l", 0.1),
    "Haematocrit": ("l/l", 100.0),
    "Creatinine": ("mg/dl", 88.4),
    "Glucose": ("mg/dl", 1 / 18.0),
    # Cholesterols and triglycerides are reported either way; the factors are the molar masses.
    "High-Density Lipoprotein Cholesterol": ("mg/dl", 1 / 38.67),
    "Total Cholesterol": ("mg/dl", 1 / 38.67),
    "Non-HDL Cholesterol": ("mg/dl", 1 / 38.67),
    "Triglycerides": ("mg/dl", 1 / 88.57),
    "Fibrinogen": ("mg/dl", 1 / 100.0),
    "Partial Pressure of Carbon Dioxide": ("kpa", 7.50062),
}
# Where a report gives a bare number, the magnitude says which unit it is: no one has a haemoglobin of
# 25 g/dL, no one has a haematocrit of 1 per cent, and no one alive has a creatinine of 20 umol/L.
GRAMS_PER_LITRE_FLOOR = 25.0
FRACTION_CEILING = 1.0
MILLIGRAMS_PER_DECILITRE_CEILING = 20.0


def in_canonical_unit(parameter: str, value: float, written: object) -> float:
    """A value in the unit this parameter's relationships are written in.

    Args:
        parameter: The canonical parameter name.
        value: The number as recorded.
        written: The result as recorded, unit and all.

    Returns:
        The converted value.
    """
    other, factor = OTHER_UNITS.get(parameter, ("", 1.0))
    # The unit belongs to the number that was read, which is the one before any parenthesis. A report
    # can restate a result in the other unit -- `37 % (0.37 L/L)` -- and reading the unit from the
    # restatement while reading the value from the original converts a percentage that was never a
    # fraction.
    beside = folded(str(written or "").split("(")[0]).replace(" ", "")
    if other and other in beside:
        return value * factor
    if parameter == "Haemoglobin" and value > GRAMS_PER_LITRE_FLOOR:
        return value * OTHER_UNITS["Haemoglobin"][1]
    if parameter == "Haematocrit" and value <= FRACTION_CEILING:
        return value * OTHER_UNITS["Haematocrit"][1]
    # A bare creatinine is the one that reads as a working kidney when it is read in the wrong unit:
    # taken for micromoles, 4.3 mg/dL becomes a filtration rate of three hundred.
    if parameter == "Creatinine" and value <= MILLIGRAMS_PER_DECILITRE_CEILING:
        return value * OTHER_UNITS["Creatinine"][1]
    return value


def _differential_adds_up(*parts: float) -> bool:
    """Whether a differential's parts add to the whole it was reported against.

    A differential is reported as a share of the cells counted, adding to a hundred, or as absolute
    counts, adding to the white cell count. Both are real reports, and neither adds to the other.

    Args:
        parts: The five differential values, then the white cell count.

    Returns:
        Whether they add up either way.
    """
    *shares, total = parts
    return abs(sum(shares) - 100.0) <= DIFFERENTIAL_SLACK or _near(sum(shares), total, COUNT_TOLERANCE)


RELATIONSHIPS: Dict[str, Tuple[Relationship, ...]] = {
    "Full Blood Count": (
        Relationship((*DIFFERENTIAL, "White Blood Cell Count"), _differential_adds_up,
                     "the white cell differential adds to the whole it is reported against"),
        Relationship(("Haematocrit", "Haemoglobin"),
                     lambda packed, haemoglobin: _near(packed, HAEMATOCRIT_MULTIPLE * haemoglobin, INDEX_TOLERANCE),
                     "the haematocrit runs about three times the haemoglobin"),
        Relationship(("Mean Cell Volume", "Haematocrit", "Red Blood Cell Count"),
                     lambda volume, packed, cells: _near(volume, 10.0 * packed / cells, INDEX_TOLERANCE),
                     "the mean cell volume is the haematocrit over the red cell count"),
        Relationship(("Mean Cell Haemoglobin", "Haemoglobin", "Red Blood Cell Count"),
                     lambda mass, haemoglobin, cells: _near(mass, 10.0 * haemoglobin / cells, INDEX_TOLERANCE),
                     "the mean cell haemoglobin is the haemoglobin over the red cell count"),
        Relationship(("Mean Cell Haemoglobin Concentration", "Haemoglobin", "Haematocrit"),
                     lambda strength, haemoglobin, packed: _near(strength, 100.0 * haemoglobin / packed,
                                                                 INDEX_TOLERANCE),
                     "the mean cell haemoglobin concentration is the haemoglobin over the haematocrit"),
    ),
    "Fasting Lipid Profile": (
        Relationship(("Non-HDL Cholesterol", "Total Cholesterol", "High-Density Lipoprotein Cholesterol"),
                     lambda other, total, good: abs(other - (total - good)) <= 0.3,
                     "the non-HDL cholesterol is the total less the HDL"),
    ),
}


def parameter_named(written: object, panel: str) -> Optional[str]:
    """Which of a panel's parameters this recorded name is, or `None` when it is none of them.

    A report names a measurement the way an analyser prints it -- `Hb`, `Mean Cell Hemoglobin`,
    `Free Thyroxine (Free T4)` -- so every way of writing the name is compared, not just the one the
    schema happens to use.

    Args:
        written: The name as the report records it.
        panel: The canonical panel name.

    Returns:
        The canonical parameter name.
    """
    meant = spellings_of(written)
    for parameter in PANEL_PARAMETERS.get(panel, ()):
        known = {as_name(parameter)} | {as_name(alias) for alias in PARAMETER_ALIASES.get(parameter, ())}
        if meant & known:
            return parameter
    return None


def missing_from(recorded: Tuple[str, ...], panel: str) -> Tuple[str, ...]:
    """The parameters a panel reports that this report does not carry.

    Args:
        recorded: The metric names the report carries.
        panel: The canonical panel name.

    Returns:
        The canonical names of the parameters absent, empty for a panel that measures one thing.
    """
    held = {parameter_named(name, panel) for name in recorded}
    return tuple(parameter for parameter in PANEL_PARAMETERS.get(panel, ()) if parameter not in held)


# How a request names a panel it knows by another name, matched against the panel's own words.
PANEL_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Full Blood Count": ("fbc", "cbc", "complete blood count", "blood count"),
    "Electrolytes and Renal Function": ("u e", "u and e", "ue", "urea and electrolytes", "renal function",
                                        "kidney function", "rft"),
    "Liver Function Tests": ("lft", "lfts", "liver panel"),
    "Fasting Lipid Profile": ("lipids", "lipid panel", "lipid profile"),
    "Thyroid Function Tests": ("tft", "tfts", "thyroid panel"),
    "Coagulation Screen": ("coagulation", "clotting screen"),
}


# Analytes a caller asks for that the panels above do not list, or that are written in more ways than
# `PARAMETER_ALIASES` allows for. Only a lookup reads these; a panel is never checked against them.
LOOKUP_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Glucose": ("blood glucose", "random glucose", "fasting glucose", "random blood glucose",
                "fasting blood glucose", "serum glucose", "blood sugar", "rbs", "fbs", "fasting plasma glucose",
                "capillary glucose", "capillary blood glucose", "plasma glucose"),
    "Glycated Haemoglobin": ("hba1c", "hemoglobin a1c", "a1c", "glycosylated haemoglobin"),
    "White Blood Cell Count": ("wcc", "total wcc", "wbc count", "white blood cell"),
    "Creatinine": ("creat",),
    "C-Reactive Protein": ("crp", "c reactive protein"),
    "Erythrocyte Sedimentation Rate": ("esr", "sed rate", "sedimentation rate"),
    "CD4 Count": ("cd4", "cd4 t cell count", "cd4 t lymphocyte count", "cd4 lymphocyte count",
                  "cd4 t cells", "cd4 t lymphocytes", "cd4 cell count", "cd4 lymphocytes", "cd4 cells"),
}
# What a result can be said to be measured on without being another measurement: the sample, the
# state of the patient, the unit, the visit's own tag. `Fasting Plasma Glucose` and `Glucose 06:00`
# are a glucose; `Direct Bilirubin` is not the bilirubin and `Urine Albumin-Creatinine Ratio` is not
# a creatinine, which is why the sample that decides the analyte (urine, CSF) is not in this list.
QUALIFYING_WORDS = frozenset({
    "fasting", "random", "capillary", "plasma", "serum", "blood", "venous", "arterial", "whole",
    "point", "of", "care", "poc", "initial", "repeat", "baseline", "level", "levels", "mg", "dl",
    "mmol", "umol", "l", "g", "iu", "serial", "am", "pm", "at"})


@cache
def _every_parameter_spelling() -> Tuple[frozenset, ...]:
    """The spellings of each known parameter, one set per parameter, canonical name included."""
    canonical = {name for names in PANEL_PARAMETERS.values() for name in names} | set(PARAMETER_ALIASES)
    aliases = {name: PARAMETER_ALIASES.get(name, ()) + LOOKUP_ALIASES.get(name, ()) for name in canonical}
    aliases |= {name: LOOKUP_ALIASES[name] for name in LOOKUP_ALIASES if name not in aliases}
    return tuple(frozenset({as_name(name)} | {as_name(alias) for alias in spellings})
                 for name, spellings in aliases.items())


def is_known_analyte(test_name: str) -> bool:
    """Whether the tables know this name as a measurement, under any of its spellings.

    Args:
        test_name: The analyte as a caller writes it.
    """
    return any(as_name(test_name) in spellings for spellings in _every_parameter_spelling())


def analyte_spellings(test_name: str) -> frozenset:
    """Every folded name an analyte asked for could be recorded under.

    `haemoglobin`, `Hemoglobin`, `Hb` and `HGB` are one measurement, and a report may carry any of
    them. A name the tables do not know is compared as written.

    Args:
        test_name: The analyte as a caller writes it.

    Returns:
        The folded spellings to compare a recorded metric name against, the request itself included.
    """
    asked = as_name(test_name)
    known = frozenset().union(*(spellings for spellings in _every_parameter_spelling() if asked in spellings))
    return known | {asked}


def _differs_only_by_qualifiers(wanted: str, written: str) -> bool:
    """Whether a recorded name is the analyte asked for with a sample, a state or a time added.

    Args:
        wanted: A folded spelling of the analyte.
        written: A folded spelling of the recorded metric name.

    Returns:
        `True` if every word of `wanted` is in `written` and the rest are qualifying words or digits.
    """
    asked, recorded = set(wanted.split()), set(written.split())
    return bool(asked) and asked <= recorded and all(
        word in QUALIFYING_WORDS or word.isdigit() for word in recorded - asked)


def metric_is(wanted: frozenset, written: str) -> bool:
    """Whether a recorded metric name is one of the spellings of the analyte asked for.

    A name that carries only a qualifier beyond a spelling counts too: `Glucose, fasting`,
    `Fasting Plasma Glucose`, `Capillary Glucose` and `Glucose 06:00` are glucoses.

    Args:
        wanted: What `analyte_spellings` returned.
        written: The metric name as the report records it.
    """
    spelled = spellings_of(written)
    return bool(spelled & wanted) or any(
        _differs_only_by_qualifiers(spelling, name) for spelling in wanted for name in spelled)


def metric_mentions(test_name: str, written: str) -> bool:
    """Whether the words asked for appear, whole, in a recorded metric name.

    The looser reading, for an analyte the tables do not know: `a1c` finds `Hemoglobin A1c`.

    Args:
        test_name: The analyte as a caller writes it.
        written: The metric name as the report records it.
    """
    return f" {as_name(test_name)} " in f" {as_name(written)} "


def panel_is_named(test_name: str, panel_name: str) -> bool:
    """Whether a request names this panel, by its own words or one of its usual abbreviations.

    A name that is a known analyte names a panel only in full: `haemoglobin` asks for that result, not
    for a `Glycated Haemoglobin` panel that happens to share the word.

    Args:
        test_name: The panel as a caller writes it, e.g. `FBC`.
        panel_name: The panel as the report records it.
    """
    asked = {as_name(test_name)}
    for panel, aliases in PANEL_ALIASES.items():
        names = {as_name(panel), *(as_name(alias) for alias in aliases)}
        if asked & names:
            asked |= names
    written = as_name(panel_name)
    if written in asked:
        return True
    return not is_known_analyte(test_name) and any(f" {name} " in f" {written} " for name in asked if name)
