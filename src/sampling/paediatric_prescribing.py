"""
Age-appropriate substitutes for drugs a child in the corpus should not have been given.

Three classes of order reach children who are too young for them: tetracyclines before the
permanent teeth have formed, a fluoroquinolone where a cephalosporin is the paediatric first
line, and oral therapy for an illness that needs a parenteral one. Each substitution below is
the standard alternative for that indication rather than a generic swap, and each is dosed by
the weight recorded at the encounter.

Two orders that look like the same mistake are deliberately left alone. Ciprofloxacin for
bacillary dysentery is the WHO Pocket Book first line at any age, and aspirin given on an ACS
pathway is the indicated drug even for an adolescent -- the Reye's-syndrome caution applies to
febrile viral illness, not to acute coronary syndrome.
"""

import re
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

TETRACYCLINE_MIN_AGE_YEARS = 8.0
FLUOROQUINOLONE_MIN_AGE_YEARS = 12.0

_DOSE_ROUNDING_MG = 10


@dataclass(frozen=True)
class Order:
    """One prescription, as an encounter records it."""

    drug_name: str
    dosage: float
    dosage_unit: str
    route: str
    frequency: str
    duration: str

    def as_sentences(self) -> Tuple[str, ...]:
        """The drug line in each shape the plan prose writes it.

        A numbered plan joins the duration with "for" when it counts days and with a comma when
        it does not ("single dose"), so both spellings have to be recognised.
        """
        dose = int(self.dosage) if float(self.dosage).is_integer() else self.dosage
        stem = f"{self.drug_name} {dose} {self.dosage_unit} {self.route} {self.frequency}"
        return (f"{stem} for {self.duration}", f"{stem}, {self.duration}")


@dataclass(frozen=True)
class Substitution:
    """A replacement order and the dose that generates it."""

    drug_name: str
    mg_per_kg: float
    route: str
    frequency: str
    duration: str


# Indication -> the paediatric alternative to a tetracycline.
_TETRACYCLINE_ALTERNATIVES: Dict[str, Substitution] = {
    "cholera": Substitution("azithromycin", 20.0, "oral", "every 24 hours", "single dose"),
    "brucell": Substitution("co-trimoxazole", 5.0, "oral", "twice daily", "6 weeks"),
    "leptospirosis": Substitution("ceftriaxone", 50.0, "intravenous", "once daily", "7 days"),
}
_TETRACYCLINE_DEFAULT = Substitution("azithromycin", 10.0, "oral", "once daily", "3 days")

# Indication -> the paediatric alternative to a fluoroquinolone. Indications absent from this
# table keep the fluoroquinolone, because no better first line exists for them at that age.
_FLUOROQUINOLONE_ALTERNATIVES: Dict[str, Substitution] = {
    "pyelonephritis": Substitution("cefixime", 8.0, "oral", "once daily", "10 days"),
}

# The drugs this module introduces. Prose that names one of them is prose this module wrote, so
# its dose may be realigned to the record; every other drug line is left exactly as the corpus
# has it, because a plan legitimately quotes a weight-based dose the record stores as a total.
SUBSTITUTE_DRUG_NAMES = frozenset(
    substitution.drug_name
    for table in (_TETRACYCLINE_ALTERNATIVES, _FLUOROQUINOLONE_ALTERNATIVES)
    for substitution in table.values()
) | {_TETRACYCLINE_DEFAULT.drug_name}

_TETRACYCLINES = re.compile(r"doxycyclin|tetracyclin", re.I)
_FLUOROQUINOLONES = re.compile(r"ciprofloxacin|levofloxacin|ofloxacin", re.I)
_SYSTEMIC_ROUTES = frozenset({"oral", "iv", "intravenous", "im", "intramuscular", ""})


def _rounded(milligrams: float) -> float:
    """Doses rounded to something a dispensary can actually measure."""
    return float(max(_DOSE_ROUNDING_MG, round(milligrams / _DOSE_ROUNDING_MG) * _DOSE_ROUNDING_MG))


def _alternative_for(indication: str, table: Dict[str, Substitution]) -> Optional[Substitution]:
    """The substitution whose indication key appears in the recorded diagnosis."""
    for key, substitution in table.items():
        if key in indication.lower():
            return substitution
    return None


def substitute(order: Order, indication: str, age: float, weight_kg: float) -> Optional[Order]:
    """The age-appropriate replacement for an order, if the order needs one.

    Args:
        order: The prescription as recorded.
        indication: The encounter's diagnosis, which decides the alternative.
        age: The patient's age at the encounter, in years.
        weight_kg: The weight recorded at the encounter, used to dose the replacement.

    Returns:
        The replacement order, or `None` when the original is appropriate.
    """
    if order.route.lower() not in _SYSTEMIC_ROUTES or weight_kg <= 0:
        return None
    if _TETRACYCLINES.search(order.drug_name) and age < TETRACYCLINE_MIN_AGE_YEARS:
        chosen = _alternative_for(indication, _TETRACYCLINE_ALTERNATIVES) or _TETRACYCLINE_DEFAULT
    elif _FLUOROQUINOLONES.search(order.drug_name) and age < FLUOROQUINOLONE_MIN_AGE_YEARS:
        chosen = _alternative_for(indication, _FLUOROQUINOLONE_ALTERNATIVES)
    else:
        return None
    if chosen is None:
        return None
    return Order(chosen.drug_name, _rounded(chosen.mg_per_kg * weight_kg), "mg",
                 chosen.route, chosen.frequency, chosen.duration)


def rewritten_plan(text: str, replaced: Order, replacement: Order) -> str:
    """Plan prose with every reference to the replaced drug pointing at its substitute.

    Both the numbered drug line and the narrative sentence that repeats the regimen mention the
    drug, so the name is replaced wherever it appears and the dose line is rebuilt in full.

    Args:
        text: The plan or post-discharge plan as written.
        replaced: The order being withdrawn.
        replacement: The order taking its place.

    Returns:
        The rewritten prose.
    """
    for withdrawn_line, substituted_line in zip(replaced.as_sentences(), replacement.as_sentences()):
        text = text.replace(withdrawn_line, substituted_line)
    name = re.compile(re.escape(replaced.drug_name), re.I)
    return name.sub(lambda match: _matching_case(match.group(0), replacement.drug_name), text)


def _matching_case(original: str, replacement: str) -> str:
    """Keeps a drug name capitalized where the sentence capitalized the one it replaces."""
    return replacement.capitalize() if original[:1].isupper() else replacement


def with_dose_restated(text: str, drug_name: str, dosage: float, dosage_unit: str) -> str:
    """Prose in which one drug carries the dose its prescription now records.

    A narrative that repeats the regimen ("Treated with co-trimoxazole 40 mg, streptomycin 0.3 g")
    keeps the old figure when the order alone is corrected, so the figure is rewritten from the
    order itself wherever the drug is named with a dose in the same unit.

    Args:
        text: The plan, post-discharge plan or course narrative.
        drug_name: The drug whose figure is being restated.
        dosage: The dose the order now records.
        dosage_unit: The unit that dose is recorded in.

    Returns:
        The realigned prose.
    """
    figure = int(dosage) if float(dosage).is_integer() else dosage
    named_with_a_dose = re.compile(rf"\b({re.escape(drug_name)})\s+[\d.]+\s*{re.escape(dosage_unit)}\b", re.I)
    return named_with_a_dose.sub(rf"\g<1> {figure} {dosage_unit}", text)


def aligned_doses(text: str, orders: Sequence[Order]) -> str:
    """Prose in which every substituted drug carries the dose its prescription records.

    Args:
        text: The plan, post-discharge plan or course narrative.
        orders: The encounter's prescriptions as recorded.

    Returns:
        The realigned prose.
    """
    for order in orders:
        if order.drug_name in SUBSTITUTE_DRUG_NAMES:
            text = with_dose_restated(text, order.drug_name, order.dosage, order.dosage_unit)
    return text
