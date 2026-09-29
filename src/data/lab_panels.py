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
from typing import Dict, Optional, Tuple

from data.clinical_text import as_name, spellings_of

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
# A differential is read off the same hundred cells, so its parts add to a hundred. Three points of
# slack covers the rounding a report does to whole per cents.
DIFFERENTIAL_SLACK = 3.0
# A haematocrit runs about three times the haemoglobin in g/dL. The rule is a rule of thumb, so the
# tolerance is wide enough not to fault a real pair.
HAEMATOCRIT_MULTIPLE = 3.0
INDEX_TOLERANCE = 0.15

RELATIONSHIPS: Dict[str, Tuple[Relationship, ...]] = {
    "Full Blood Count": (
        Relationship(DIFFERENTIAL, lambda *parts: abs(sum(parts) - 100.0) <= DIFFERENTIAL_SLACK,
                     "the white cell differential adds to a hundred per cent"),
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
