"""
Stops an order measuring a drug in a unit the drug is not given in.

A prescription is a quantity and a unit, and the unit is not decoration: it says what kind of thing
is being counted. Oxygen is a flow, so it is litres a minute -- fifteen orders had it in millilitres,
eight in units an hour, three in units and one in grams. Potassium is an amount of substance, so it
is millimoles; twelve orders had twenty units, where the same record elsewhere writes twenty
millimoles. Dobutamine, nitroglycerin and norepinephrine are not measured in units at all.

Where the form is counted rather than weighed, the unit is the thing counted. An inhaler delivers
puffs, a bottle of eye drops delivers drops, oral rehydration salts come in sachets, antivenom in
vials, a fixed-dose antiretroviral in tablets. Eighty-odd orders called all of these "units", which
reads as though two puffs of salbutamol and two units of blood were the same kind of measurement.

Insulin, blood and the enzymes genuinely are counted in units, and those orders were right. Four
other things were not:

Insulin glargine is a subcutaneous depot. Twenty-one orders gave it by mouth, twice daily, which is
neither how it is absorbed nor how it is dosed; those become the once-daily subcutaneous injection
the rest of the corpus writes.

An infusion rate is not a dose. Two regular-insulin orders read "0.1 units, once daily" where the
note beside them says "0.1 units/kg/hr" -- the per-kilogram rate had been copied into the dose box
and the weight dropped. A heparin bolus of seventy units/kg became "70 units", a quarter of the
dose a child would get. These become the rate or the bolus the note describes, at the weight the
visit records.

Pancreatic enzymes are dosed in lipase units, twenty-five thousand with a meal. Eight orders had
them in milligrams, grams, or at twenty-five and twenty-five hundred -- the same number with the
thousands lost.

And one order would have killed the patient: propranolol "50 mg bolus then 1 mg/kg/hr" in a
ninety-one-year-old in thyroid storm, where the dose is one milligram given slowly and repeated to
ten.

Usage:
    python src/sampling/let_the_dose_be_in_the_unit_the_drug_is_given_in.py [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}
# What each form is counted in, and which orders are in a unit that counts nothing of the kind.
A_COUNTED_UNIT = frozenset({"units", "units/hour", "unit"})
THE_UNIT_ITS_FORM_IS_COUNTED_IN: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"inhal(?:er|ation)|aerosol|actuation|per puff", re.I), "puff"),
    (re.compile(r"ophthalmic|eye drop", re.I), "drop"),
    (re.compile(r"nasal spray", re.I), "spray"),
    (re.compile(r"rehydration salt", re.I), "sachet"),
    (re.compile(r"antivenom|antivenin", re.I), "vial"),
    (re.compile(r"pancreatin\b", re.I), "capsule"),
    (re.compile(r"\btablets?\b|multivitamin|double strength|"
                r"tenofovir|abacavir|sulfadoxine", re.I), "tablet"),
)
# Oxygen is a flow of gas. A figure in millilitres is millilitres a minute, so a thousand of them
# are one litre; a figure in any other unit is the litres a minute somebody wrote the wrong unit on.
OXYGEN = re.compile(r"\boxygen\b", re.I)
OXYGEN_FLOWS_IN = "L/min"
MILLILITRES_IN_A_LITRE = 1000.0
# An amount of substance, which the corpus writes in millimoles everywhere it writes it correctly.
IN_MILLIMOLES = re.compile(r"potassium chloride|sodium bicarbonate", re.I)
MILLIMOLES = "mmol"
# Drugs titrated by the microgram, never by the unit. Dobutamine is dosed to body weight; the other
# two are not.
AN_INFUSION_IN_MICROGRAMS: Dict[str, str] = {
    "dobutamine": "mcg/kg/min",
    "nitroglycerin": "mcg/min",
    "norepinephrine": "mcg/min",
    "noradrenaline": "mcg/min",
}
# A depot insulin, which is injected under the skin once a day and cannot be swallowed.
A_BASAL_INSULIN = re.compile(r"insulin glargine|insulin detemir|insulin degludec|glargine", re.I)
BY_INJECTION_UNDER_THE_SKIN = "subcutaneous"
ONCE_A_DAY = "once daily"
# Pancreatic enzyme replacement, in lipase units, at the dose that goes with a meal. Anything below
# the floor is the same figure with its thousands lost.
A_PANCREATIC_ENZYME = re.compile(r"pancrelipase|creon", re.I)
LIPASE_UNITS_WITH_A_MEAL = 25000.0
A_LIPASE_DOSE_IS_AT_LEAST = 10000.0
# However heavy the patient, a loading bolus of unfractionated heparin stops here.
A_HEPARIN_BOLUS_AT_MOST = 5000.0


class AsItShouldRead(NamedTuple):
    """One order the corpus got wrong in a way only its own record can settle.

    Attributes:
        drug: Which of the visit's orders, by name.
        dosage: The quantity, or `None` to leave it.
        unit: The unit, or `None` to leave it.
        route: The route, or `None` to leave it.
        frequency: The frequency, or `None` to leave it.
        duration: The duration, or `None` to leave it.
        per_kilogram: Multiply the visit's recorded weight by this to get the quantity.
        rounded_to: What a weight-based quantity is rounded to, as it would be drawn up.
        at_most: The largest single dose, where the drug has a ceiling whatever the weight.
    """

    drug: str
    dosage: Optional[float] = None
    unit: Optional[str] = None
    route: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    per_kilogram: Optional[float] = None
    rounded_to: float = 0.5
    at_most: Optional[float] = None


# Orders whose right value is a reading of the note beside them, keyed by patient and visit.
WHAT_THESE_ORDERS_SHOULD_SAY: Dict[Tuple[str, int], AsItShouldRead] = {
    # "Regular insulin infusion started at 0.1 units/kg/hr" -- the rate, not a daily dose.
    ("PT000031", 10): AsItShouldRead("Regular insulin", unit="units/hour",
                                     frequency="continuous infusion", per_kilogram=0.1),
    ("PT000190", 12): AsItShouldRead("Regular insulin", unit="units/hour",
                                     frequency="continuous infusion", per_kilogram=0.1),
    # "a weight-based unfractionated heparin bolus (70 units/kg)".
    # A bolus drawn up in thousands, and capped: 70 units/kg on an 87 kg man is over the ceiling.
    ("PT000240", 24): AsItShouldRead("unfractionated heparin", per_kilogram=70.0,
                                     rounded_to=500.0, at_most=A_HEPARIN_BOLUS_AT_MOST),
    # "Unfractionated heparin infusion started with target aPTT 60-80 s" -- an hourly rate.
    ("PT000124", 22): AsItShouldRead("unfractionated heparin", unit="units/hour",
                                     frequency="continuous infusion"),
    # "Pancrelipase 2500 units PO with each main meal" -- the frequency says the meal, not the day.
    ("PT000384", 17): AsItShouldRead("pancrelipase (Creon)", frequency="three times daily"),
    # Fifty milligrams of propranolol intravenously would stop a 91-year-old's heart.
    ("PT000173", 29): AsItShouldRead("propranolol", dosage=1.0, unit="mg",
                                     frequency="every 5 minutes",
                                     duration="to a maximum of 10 mg"),
}
# A figure and its unit are separated by a narrow no-break space throughout the corpus, so a note
# is matched and rewritten with one.
THIN = " "
_GAP = r"[\s ]"
# Where the note tells the same story as the order it sits beside, it is corrected with it.
AS_THE_NOTE_SHOULD_READ: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(rf"IV propranolol 50{_GAP}mg bolus over 10{_GAP}min, then start infusion "
                rf"1{_GAP}mg/kg/hr titrated to HR <100\."),
     f"IV propranolol 1{THIN}mg by slow injection, repeated every 5{THIN}minutes to a maximum of "
     f"10{THIN}mg, then 60{THIN}mg orally every 6{THIN}hours, titrated to HR <100."),
    (re.compile(rf"nitroglycerin infusion 10{_GAP}units/hour"),
     f"nitroglycerin infusion 10{THIN}micrograms/minute"),
    (re.compile(rf"dobutamine infusion 5{_GAP}units/h\b"),
     f"dobutamine infusion 5{THIN}micrograms/kg/minute"),
    (re.compile(rf"Pancrelipase 25{_GAP}mg PO with each main meal and snack; increase to "
                rf"30{_GAP}mg if steatorrhoea"),
     f"Pancrelipase 25,000{THIN}units of lipase PO with each main meal and snack; increase to "
     f"30,000{THIN}units if steatorrhoea"),
    (re.compile(rf"Pancrelipase 2500{_GAP}units"), f"Pancrelipase 25,000{THIN}units"),
    (re.compile(rf"pancrelipase 2500{_GAP}units"), f"pancrelipase 25,000{THIN}units"),
    (re.compile(rf"pancrelipase 25{_GAP}mg \(approximately 0\.43{_GAP}mg/kg\) orally "
                rf"three times daily"),
     f"pancrelipase 25,000{THIN}units of lipase orally three times daily"),
)


def as_a_flow_of_gas(dosage: float, unit: str) -> Tuple[float, str]:
    """An oxygen order as the litres a minute it is.

    Args:
        dosage: The quantity as written.
        unit: The unit as written.

    Returns:
        The quantity and `L/min`.
    """
    if unit == "mL" and dosage >= MILLILITRES_IN_A_LITRE:
        return dosage / MILLILITRES_IN_A_LITRE, OXYGEN_FLOWS_IN
    return dosage, OXYGEN_FLOWS_IN


def the_unit_it_is_given_in(drug: str, dosage: float, unit: str) -> Tuple[float, str]:
    """One order's quantity and unit, in the unit the drug is actually given in.

    Args:
        drug: The drug as the order names it.
        dosage: The quantity as written.
        unit: The unit as written.

    Returns:
        The quantity and the unit, unchanged if the order was already right.
    """
    if OXYGEN.search(drug):
        return as_a_flow_of_gas(dosage, unit)
    if A_PANCREATIC_ENZYME.search(drug):
        quantity = dosage if dosage >= A_LIPASE_DOSE_IS_AT_LEAST else LIPASE_UNITS_WITH_A_MEAL
        return quantity, ("IU" if unit == "IU" else "units")
    if unit not in A_COUNTED_UNIT:
        return dosage, unit
    for name, microgram_unit in AN_INFUSION_IN_MICROGRAMS.items():
        if name in drug.lower():
            return dosage, microgram_unit
    if IN_MILLIMOLES.search(drug):
        return dosage, MILLIMOLES
    for form, counted in THE_UNIT_ITS_FORM_IS_COUNTED_IN:
        if form.search(drug):
            return dosage, counted
    return dosage, unit


def by_the_route_it_can_take(drug: str, route: str, frequency: str) -> Tuple[str, str]:
    """One order's route and frequency, where the drug cannot take the route given.

    Args:
        drug: The drug as the order names it.
        route: The route as written.
        frequency: The frequency as written.

    Returns:
        The route and frequency, unchanged unless the drug cannot be swallowed.
    """
    if A_BASAL_INSULIN.search(drug) and route == "oral":
        return BY_INJECTION_UNDER_THE_SKIN, ONCE_A_DAY
    return route, frequency


def _at_this_weight(order: Dict[str, Any], should: AsItShouldRead,
                    weight_kg: Optional[float]) -> None:
    """Sets an order's quantity from the patient's weight, as its note does.

    Args:
        order: The order, changed in place.
        should: How the order should read.
        weight_kg: The weight the visit recorded.
    """
    if should.per_kilogram is None or not weight_kg:
        return
    quantity = should.per_kilogram * weight_kg
    if should.at_most is not None:
        quantity = min(quantity, should.at_most)
    order["dosage"] = round(quantity / should.rounded_to) * should.rounded_to


def as_its_note_reads(order: Dict[str, Any], should: AsItShouldRead,
                      weight_kg: Optional[float]) -> bool:
    """Puts one order right where only the note beside it says what it should be.

    Args:
        order: The order, changed in place.
        should: How the order should read.
        weight_kg: The weight the visit recorded.

    Returns:
        Whether anything changed.
    """
    before = dict(order)
    for field, value in (("dosage", should.dosage), ("dosage_unit", should.unit),
                         ("route", should.route), ("frequency", should.frequency),
                         ("duration", should.duration)):
        if value is not None:
            order[field] = value
    _at_this_weight(order, should, weight_kg)
    return any(order[field] != before.get(field) for field in order)


def _note_corrected(encounter: Dict[str, Any]) -> int:
    """Corrects a note that tells the same wrong story as the order beside it.

    Args:
        encounter: One visit.

    Returns:
        How many of the note's fields changed.
    """
    note = (encounter.get("note") or {}).get("note") or {}
    changed = 0
    for field, written in list(note.items()):
        if not isinstance(written, str):
            continue
        corrected = written
        for wrong, right in AS_THE_NOTE_SHOULD_READ:
            corrected = wrong.sub(right, corrected)
        if corrected != written:
            note[field] = corrected
            changed += 1
    return changed


def corrected_for(mrn: str, encounters: Any) -> Tuple[int, int, Counter]:
    """Puts one patient's orders into the units their drugs are given in.

    Args:
        mrn: The patient's record number.
        encounters: The patient's visits, changed in place.

    Returns:
        How many orders changed, how many note fields changed, and what changed in each.
    """
    orders = fields = 0
    what: Counter = Counter()
    for encounter in encounters or []:
        event = int((encounter.get("metadata") or {}).get("event_index") or 0)
        weight_kg = (encounter.get("vitals") or {}).get("weight_kg")
        should = WHAT_THESE_ORDERS_SHOULD_SAY.get((mrn, event))
        for order in encounter.get("medications") or []:
            drug = str(order.get("drug_name") or "")
            before = (order.get("dosage"), order.get("dosage_unit"), order.get("route"),
                      order.get("frequency"))
            if should and should.drug.lower() == drug.lower():
                if as_its_note_reads(order, should, weight_kg):
                    what["read as its note reads"] += 1
            order["dosage"], order["dosage_unit"] = the_unit_it_is_given_in(
                drug, float(order.get("dosage") or 0.0), str(order.get("dosage_unit") or ""))
            order["route"], order["frequency"] = by_the_route_it_can_take(
                drug, str(order.get("route") or ""), str(order.get("frequency") or ""))
            after = (order.get("dosage"), order.get("dosage_unit"), order.get("route"),
                     order.get("frequency"))
            if after != before:
                orders += 1
                what[f"{before[1]} -> {after[1]}" if before[1] != after[1] else "dose or route"] += 1
        fields += _note_corrected(encounter)
    return orders, fields, what


def _cohort(cohort: str, dry_run: bool) -> Dict[str, Any]:
    """Puts one cohort's orders into the units their drugs are given in.

    Args:
        cohort: Which cohort.
        dry_run: Report without writing.

    Returns:
        What changed.
    """
    emr_file = COHORT_FILES[cohort]
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    orders = fields = 0
    what: Counter = Counter()
    for mrn, encounters in emr.items():
        changed_orders, changed_fields, detail = corrected_for(mrn, encounters)
        orders += changed_orders
        fields += changed_fields
        what.update(detail)
    if (orders or fields) and not dry_run:
        write(DATA_DIR / emr_file, emr)
    return {"orders": orders, "note_fields": fields, "what": what.most_common(14)}


def main() -> None:
    """Let every dose be in the unit its drug is given in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()
