"""
Corrects medication orders in the EMR whose numbers or schedule cannot be right.

Four kinds of error, all of which read as a real order until you check the arithmetic:

  * a rate written as a dose -- an insulin infusion charted as "8 units every 24 hours" when
    it runs at units per hour, so the chart reads as a twentieth of the real dose;
  * a one-off written as a schedule -- tetanus toxoid, antitoxin, immunoglobulin, benzathine
    penicillin and thrombolytics charted "once daily", which would mean giving them again;
  * a loading dose written as maintenance -- phenytoin 1200 mg charted daily rather than once;
  * a drug whose number belongs to a different drug -- levetiracetam at an interferon beta
    dose and route, artesunate charted at its per-kilogram figure, statin and thiazide doses
    several times their maximum.

It also completes an antiretroviral regimen left as a single drug, which is never a
prescription anyone would write.

Usage:
    python src/sampling/fix_prescription_errors.py [--cohort train|eval|both] [--dry-run]
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "viz"))

from clinical_rules import DOSES_PER_DAY

from sampling.paediatric_prescribing import with_dose_restated
from schema.EMR import DosageUnit, Frequency
from data.corpus_files import write

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EMR_FILES = {"train": DATA_DIR / "emr.json", "eval": DATA_DIR / "emr_eval.json"}
PATIENT_FILES = {"train": DATA_DIR / "patients.json", "eval": DATA_DIR / "patient_eval.json"}

ONCE_ONLY = Frequency.ONCE_ONLY.value
ON_SCHEDULED_DAYS = Frequency.ON_SCHEDULED_DAYS.value
CONTINUOUS = Frequency.CONTINUOUS_INFUSION.value
ONCE_DAILY = Frequency.ONCE_DAILY.value
TWICE_DAILY = Frequency.TWICE_DAILY.value

# A duration that describes a dose given once, however the frequency column was filled in.
GIVEN_ONCE = re.compile(r"single[a-z0-9 -]*(?:dose|bolus|infusion)|loading|stat\b|2 drops", re.I)
# Insulin given with concentrated dextrose is the stat dose that drives potassium back into cells,
# not a standing daily order.
WITH_DEXTROSE = re.compile(r"dextrose", re.I)
# A drug that runs at a rate rather than in repeated doses.
RUNS_AT_A_RATE = re.compile(r"infusion|/hour|per hour", re.I)
# A schedule, as opposed to "as needed", which is a legitimate way to chart a rescue bolus.
SCHEDULED = frozenset({Frequency.ONCE_DAILY.value, Frequency.EVERY_24_HOURS.value,
                       Frequency.TWICE_DAILY.value, Frequency.THREE_TIMES_DAILY.value,
                       Frequency.FOUR_TIMES_DAILY.value, Frequency.EVERY_6_HOURS.value,
                       Frequency.EVERY_8_HOURS.value, Frequency.EVERY_12_HOURS.value})

ANTIRETROVIRALS = ("lamivudine", "emtricitabine", "dolutegravir", "efavirenz", "nevirapine", "abacavir",
                   "zidovudine", "atazanavir", "lopinavir", "ritonavir", "raltegravir", "darunavir")
# WHO's preferred first-line backbone, added where a regimen was left as one drug.
REGIMEN_PARTNERS = (("lamivudine", 300.0, "mg"), ("dolutegravir", 50.0, "mg"))

# An insulin infusion runs at 0.1 units/kg/hour; charted as a plain number of units it reads
# as a whole day's dose, roughly a twentieth of what the patient is actually receiving.
INSULIN_UNITS_PER_KG_PER_HOUR = 0.1
INSULIN_RATE_STEP = 0.5
INSULIN_RATE_BOUNDS = (1.0, 15.0)
UNITS_PER_HOUR = DosageUnit.UNITS_PER_HOUR.value

ARTESUNATE_MG_PER_KG = 2.4
# WHO gives small bodies a higher dose per kilogram, because artesunate clears faster in them.
ARTESUNATE_MG_PER_KG_FOR_A_SMALL_BODY = 3.0
A_SMALL_BODY_IS_UNDER_KG = 20.0
ARTESUNATE_MIN_WEIGHT_KG = 5.0
TREATMENT_DOSE_ENOXAPARIN_MG_PER_KG = 1.0
# Drugs dosed by body weight. A fixed total for every patient is the commonest way these go wrong:
# 144 mg of artesunate is right for a sixty-kilogram adult and a third of the dose for a
# hundred-and-ten-kilogram one. `at_frequency` names the schedule that makes the order a weight-based
# one at all: enoxaparin twelve-hourly is a treatment dose and follows the weight, while enoxaparin
# once daily is the fixed 40 mg prophylactic dose and must be left alone.
#
# `tolerance` is how far the charted total may sit from the weight-based figure before it is the
# wrong dose rather than rounding to what can be given. Artesunate is drawn by volume from a
# reconstituted vial, so the figure can follow the weight exactly and a wide tolerance only hides
# fixed-total errors; enoxaparin comes in fixed syringes, so `step` rounds to one that exists.
WEIGHT_BASED_DOSES = {
    "artesunate": {"mg_per_kg": ARTESUNATE_MG_PER_KG,
                   "mg_per_kg_for_a_small_body": ARTESUNATE_MG_PER_KG_FOR_A_SMALL_BODY,
                   "at_frequency": None, "tolerance": 0.05, "step": None},
    "enoxaparin": {"mg_per_kg": TREATMENT_DOSE_ENOXAPARIN_MG_PER_KG,
                   "mg_per_kg_for_a_small_body": None,
                   "at_frequency": Frequency.EVERY_12_HOURS.value, "tolerance": 0.2, "step": 10.0},
}
MIN_DOSING_WEIGHT_KG = ARTESUNATE_MIN_WEIGHT_KG
# Multibacillary leprosy is treated with three drugs; two of them is a regimen that breeds resistance.
MULTIBACILLARY_LEPROSY = re.compile(r"multibacillary|lepromatous|borderline leproma", re.I)
CLOFAZIMINE = {"drug_name": "clofazimine", "dosage": 50.0, "dosage_unit": "mg", "route": "oral",
               "frequency": ONCE_DAILY, "duration": "12 months", "adherence_status_verified": True}
# The regimen as the note writes it, so the third drug can be added to the prose and the orders together.
DAPSONE_DOSE = re.compile(r"dapsone\s+\d+(?:\.\d+)?\s*mg(?:\s+oral)?(?:\s+daily)?", re.I)
CLOFAZIMINE_IN_PROSE = ", clofazimine 50 mg daily"
# Chlordiazepoxide covers the days of alcohol withdrawal and is not a maintenance drug.
CHLORDIAZEPOXIDE = re.compile(r"chlordiazepoxide", re.I)
LONG_TERM = re.compile(r"long.term|indefinite|ongoing|continuous|maintenance", re.I)
WITHDRAWAL_COURSE = "7 days, reducing"
# The smallest capsule the drug is made in; anything below it is a dose nobody could dispense.
SMALLEST_CHLORDIAZEPOXIDE_CAPSULE_MG = 5.0
WITHDRAWAL_CHLORDIAZEPOXIDE_MG = 10.0
# Maximum licensed daily dose, above which the number belongs to another drug. A schedule is part of
# the dose: ten milligrams of amlodipine twice a day is twice its maximum, written as if it were not.
DAILY_MAXIMUM_MG = {"atorvastatin": 80.0, "hydrochlorothiazide": 50.0, "simvastatin": 80.0,
                    "amlodipine": 10.0}
# Levetiracetam charted in micrograms by a subcutaneous or intramuscular route is an
# interferon beta order under the wrong name; the real drug is an oral tablet.
# An interferon beta order (30 mcg intramuscular once weekly, for multiple sclerosis) was filled with
# anti-epileptic drug names. These are the oral maintenance orders each is actually written as.
ORAL_MAINTENANCE = {
    "levetiracetam": {"dosage": 500.0, "dosage_unit": "mg", "route": "oral",
                      "frequency": TWICE_DAILY, "duration": "long-term"},
    "carbamazepine": {"dosage": 200.0, "dosage_unit": "mg", "route": "oral",
                      "frequency": TWICE_DAILY, "duration": "long-term"},
    "sodium valproate": {"dosage": 500.0, "dosage_unit": "mg", "route": "oral",
                         "frequency": TWICE_DAILY, "duration": "long-term"},
}
INTERFERON_UNIT = "mcg"
# The brand the leaked order came from, still carried in the drug name.
INTERFERON_BRAND = re.compile(r"\s*\((?:Avonex|Rebif|Betaferon|Plegridy)\)", re.I)

# Drugs whose whole dose is worked out from the weight, and the milligrams per kilogram each takes,
# for an order that carries no dose at all. Alteplase for a stroke is capped at ninety milligrams.
WEIGHT_IS_THE_DOSE = {"alteplase": (0.9, 90.0)}
# Doses recorded below any real dose of the drug, with the adult dose each is written as.
STANDARD_ADULT_DOSE_MG = {"spironolactone": 25.0}
IMPLAUSIBLY_SMALL_DOSE_MG = 5.0

# A duration that names the days of a course -- "days 0, 3, 7 and 14" -- is a schedule, not an
# interval that repeats, so no daily frequency can be true of it.
DATED_COURSE = re.compile(r"\bdays? \d+(?:[,\s]|$)", re.I)

# A vaccine or antitoxin is one injection; a daily schedule lasting a single day is that injection
# written as though it repeated.
GIVEN_ONCE_BY_NATURE = re.compile(r"vaccine|toxoid|immunoglobulin|antitoxin|antivenom", re.I)
SINGLE_DAY = re.compile(r"^1 day$", re.I)


def correct_orders(events: List[Dict[str, Any]], weight_kg: Optional[float], tally: Counter) -> int:
    """Correct every medication order of one patient that cannot be right as written.

    Args:
        events: The patient's EMR events, updated in place.
        weight_kg: The patient's weight, used where an event recorded none of its own.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many orders changed.
    """
    changed = 0
    for event in events:
        orders = event.get("medications") or []
        weighed = (event.get("vitals") or {}).get("weight_kg") or weight_kg
        for order in orders:
            corrections = (_correct_order(order, weighed, tally),
                           _cap_retinol_in_pregnancy(order, event, tally),
                           _dose_by_weight(order, weighed, tally),
                           _correct_withdrawal_course(order, tally),
                           _dose_from_the_weight(order, weighed, tally))
            if any(corrections) or _weight_rule(order) is not None:
                _restate_dose_in_note(event, order)
            changed += sum(1 for corrected in corrections if corrected)
        changed += _complete_regimen(event, orders, tally)
        changed += _complete_leprosy_regimen(event, orders, tally)
    return changed


def _dose_by_weight(order: Dict[str, Any], weight_kg: Optional[float], tally: Counter) -> bool:
    """Put a weight-based drug on this patient's weight.

    Args:
        order: One medication order, corrected in place.
        weight_kg: The patient's weight.
        tally: Counter of what was corrected, updated in place.

    Returns:
        Whether the order changed.
    """
    rule = _weight_rule(order)
    if rule is None or not weight_kg:
        return False
    wanted = _dose_this_body_wants(rule, weight_kg)
    charted = order.get("dosage") or 0.0
    if abs(charted - wanted) / wanted <= rule["tolerance"]:
        return False
    order["dosage"] = wanted
    tally["a weight-based dose charted as a fixed amount"] += 1
    return True


def _dose_this_body_wants(rule: Dict[str, Any], weight_kg: float) -> float:
    """The dose a weight-based rule gives this body, rounded to what can be given.

    Args:
        rule: One entry of `WEIGHT_BASED_DOSES`.
        weight_kg: The patient's weight.

    Returns:
        The dose in milligrams.
    """
    dosing_weight = max(weight_kg, MIN_DOSING_WEIGHT_KG)
    for_a_small_body = rule["mg_per_kg_for_a_small_body"]
    per_kg = rule["mg_per_kg"]
    if for_a_small_body is not None and dosing_weight < A_SMALL_BODY_IS_UNDER_KG:
        per_kg = for_a_small_body
    wanted = per_kg * dosing_weight
    step = rule["step"]
    if step:
        return round(step * round(wanted / step), 1)
    return round(wanted, 1)


def _restate_dose_in_note(event: Dict[str, Any], order: Dict[str, Any]) -> None:
    """Rewrite the figure the note gives this drug, so the prose and the order agree.

    A weight-based order is realigned whether or not this run changed it, since a note that
    quotes a figure the chart does not hold is the same fault either way.

    Args:
        event: The EMR event whose note is corrected in place.
        order: The order whose dose has just been corrected.
    """
    note = (event.get("note") or {}).get("note") or {}
    for field, written in note.items():
        if isinstance(written, str):
            note[field] = with_dose_restated(written, order["drug_name"], order["dosage"],
                                             order["dosage_unit"])


def _dose_from_the_weight(order: Dict[str, Any], weight_kg: Optional[float], tally: Counter) -> bool:
    """Give an order with no dose at all the dose the patient's weight decides.

    Args:
        order: One medication order, corrected in place.
        weight_kg: The patient's weight.
        tally: Counter of what was corrected, updated in place.

    Returns:
        Whether the order changed.
    """
    if (order.get("dosage") or 0.0) > 0 or not weight_kg:
        return False
    drug = (order.get("drug_name") or "").lower()
    rule = next((figures for name, figures in WEIGHT_IS_THE_DOSE.items() if name in drug), None)
    if rule is None:
        return False
    per_kg, ceiling = rule
    order["dosage"] = round(min(per_kg * weight_kg, ceiling), 1)
    order["dosage_unit"] = DosageUnit.MG.value
    tally["an order charted with no dose at all"] += 1
    return True


def _weight_rule(order: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The weight-based dosing rule this order falls under, or `None` if it is not one."""
    if order.get("dosage_unit") != DosageUnit.MG.value:
        return None
    drug = (order.get("drug_name") or "").lower()
    rule = next((rule for name, rule in WEIGHT_BASED_DOSES.items() if name in drug), None)
    if rule is None:
        return None
    at_frequency = rule["at_frequency"]
    if at_frequency is not None and order.get("frequency") != at_frequency:
        return None
    return rule


def _correct_withdrawal_course(order: Dict[str, Any], tally: Counter) -> bool:
    """Hold chlordiazepoxide to a withdrawal course at a dose that can be dispensed.

    Args:
        order: One medication order, corrected in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        Whether the order changed.
    """
    if not CHLORDIAZEPOXIDE.search(order.get("drug_name") or ""):
        return False
    changed = False
    if LONG_TERM.search(str(order.get("duration") or "")):
        order["duration"] = WITHDRAWAL_COURSE
        tally["a withdrawal drug charted as maintenance"] += 1
        changed = True
    below_capsule = (order.get("dosage") or 0.0) < SMALLEST_CHLORDIAZEPOXIDE_CAPSULE_MG
    if below_capsule and order.get("dosage_unit") == DosageUnit.MG.value:
        order["dosage"] = WITHDRAWAL_CHLORDIAZEPOXIDE_MG
        tally["a dose below the smallest capsule of the drug"] += 1
        changed = True
    return changed


def _complete_leprosy_regimen(event: Dict[str, Any], orders: List[Dict[str, Any]], tally: Counter) -> int:
    """Give multibacillary leprosy the third drug of its regimen, in the orders and in the note.

    Only a note that writes the regimen out is corrected, so that the orders and the prose always
    name the same three drugs.

    Args:
        event: One EMR event, read for what was diagnosed and corrected in place.
        orders: Its medication orders, appended to in place.
        tally: Counter of what was corrected, updated in place.

    Returns:
        How many orders were added.
    """
    named = " ".join(str(order.get("drug_name") or "") for order in orders).lower()
    if not MULTIBACILLARY_LEPROSY.search(_recorded(event)) or "clofazimine" in named:
        return 0
    if "rifampicin" not in named or not _name_the_third_drug(event):
        return 0
    orders.append(dict(CLOFAZIMINE))
    tally["multibacillary leprosy treated without clofazimine"] += 1
    return 1


def _name_the_third_drug(event: Dict[str, Any]) -> bool:
    """Add clofazimine to the regimen wherever the note writes a dapsone dose.

    Args:
        event: One EMR event, whose note is corrected in place.

    Returns:
        Whether the note names the regimen, and so was corrected.
    """
    note = (event.get("note") or {}).get("note") or {}
    written = {field: value for field, value in note.items()
               if isinstance(value, str) and DAPSONE_DOSE.search(value)}
    for field, value in written.items():
        note[field] = DAPSONE_DOSE.sub(lambda found: found.group(0) + CLOFAZIMINE_IN_PROSE, value, count=1)
    return bool(written)


def _recorded(event: Dict[str, Any]) -> str:
    """What this visit says was wrong, as one string: the condition, the diagnoses and the note."""
    meta = event.get("metadata") or {}
    note = (event.get("note") or {}).get("note") or {}
    return " ; ".join([str(meta.get("linked_condition") or "")]
                      + [str(entry.get("name") or "") for entry in meta.get("diagnoses") or []]
                      + [str(value) for value in note.values() if isinstance(value, str)])


def _correct_order(order: Dict[str, Any], weight_kg: Optional[float], tally: Counter) -> bool:
    """Correct one order, returning whether anything changed."""
    before = dict(order)
    drug = (order.get("drug_name") or "").lower()
    duration = order.get("duration") or ""
    maintenance = next((standard for name, standard in ORAL_MAINTENANCE.items() if name in drug), None)
    standard_mg = next((mg for name, mg in STANDARD_ADULT_DOSE_MG.items() if name in drug), None)
    if maintenance and order.get("dosage_unit") == INTERFERON_UNIT:
        order.update(maintenance)
        order["drug_name"] = INTERFERON_BRAND.sub("", order.get("drug_name") or "")
        tally["an anti-epileptic charted at an interferon beta dose and route"] += 1
    elif standard_mg and order.get("dosage_unit") == "mg" and (order.get("dosage") or 0) < IMPLAUSIBLY_SMALL_DOSE_MG:
        order["dosage"] = standard_mg
        tally["a dose below any real dose of the drug"] += 1
    elif "artesunate" in drug and _is_per_kg_figure(order):
        order["dosage"] = _dose_this_body_wants(WEIGHT_BASED_DOSES["artesunate"], weight_kg or 0.0)
        tally["artesunate charted at its per-kilogram figure"] += 1
    elif _above_daily_maximum(drug, order):
        order["dosage"] = DAILY_MAXIMUM_MG[_maximum_key(drug)] / _doses_a_day(order)
        tally["more of the drug in a day than it is licensed for"] += 1
    if _is_insulin_infusion(drug, order, duration):
        order.update(_insulin_rate(weight_kg))
        tally["an insulin infusion rate charted as a plain dose"] += 1
    elif RUNS_AT_A_RATE.search(f"{drug} {duration}") and order.get("frequency") in SCHEDULED:
        order["frequency"] = CONTINUOUS
        tally["a rate charted as a repeated dose"] += 1
    elif "insulin" in drug and WITH_DEXTROSE.search(duration) and order.get("frequency") in SCHEDULED:
        order["frequency"] = ONCE_ONLY
        tally["insulin-dextrose for hyperkalaemia charted as a daily order"] += 1
    elif DATED_COURSE.search(duration) and order.get("frequency") in SCHEDULED:
        order["frequency"] = ON_SCHEDULED_DAYS
        tally["a course of dated doses charted as a daily schedule"] += 1
    elif GIVEN_ONCE_BY_NATURE.search(drug) and SINGLE_DAY.search(duration) and order.get("frequency") in SCHEDULED:
        order.update({"frequency": ONCE_ONLY, "duration": "single dose"})
        tally["a single injection charted as a daily schedule"] += 1
    elif GIVEN_ONCE.search(duration) and order.get("frequency") in SCHEDULED:
        order["frequency"] = ONCE_ONLY
        tally["a dose given once charted as a schedule"] += 1
    return order != before


def _is_insulin_infusion(drug: str, order: Dict[str, Any], duration: str) -> bool:
    """An insulin infusion whose rate is not a rate: either written as a plain dose, or written as the
    per-kilogram figure.

    An infusion runs at a tenth of a unit per kilogram per hour. Charted as a plain number of units it
    reads as a whole day's dose; charted as "0.1 units/hour" it reads as a tenth of a unit an hour,
    which is a twentieth of what a seventy-kilogram adult is actually receiving. The figure is the
    same either way: what is missing is the kilogram.

    Args:
        drug: The drug name, lower-cased.
        order: The order as recorded.
        duration: The order's duration.

    Returns:
        Whether the rate has to be worked out from the weight.
    """
    if "insulin" not in drug or order.get("route") != "intravenous":
        return False
    # The order says it runs at a rate in the drug name, the duration or the frequency column.
    if RUNS_AT_A_RATE.search(f"{drug} {duration} {order.get('frequency') or ''}") is None:
        return False
    if order.get("dosage_unit") != UNITS_PER_HOUR:
        return True
    return (order.get("dosage") or 0.0) <= INSULIN_UNITS_PER_KG_PER_HOUR


def _insulin_rate(weight_kg: Optional[float]) -> Dict[str, Any]:
    """The infusion written the way it is actually prescribed: units per hour, titrated."""
    low, high = INSULIN_RATE_BOUNDS
    rate = (weight_kg or 60.0) * INSULIN_UNITS_PER_KG_PER_HOUR
    stepped = round(min(max(rate, low), high) / INSULIN_RATE_STEP) * INSULIN_RATE_STEP
    return {"dosage": round(stepped, 1), "dosage_unit": UNITS_PER_HOUR, "frequency": CONTINUOUS,
            "duration": "titrated hourly against glucose and ketones"}


def _is_per_kg_figure(order: Dict[str, Any]) -> bool:
    """A dose small enough to be the milligrams-per-kilogram figure rather than the dose."""
    dosage = order.get("dosage")
    return order.get("dosage_unit") == "mg" and isinstance(dosage, (int, float)) and dosage <= 10


def _maximum_key(drug: str) -> str:
    return next(name for name in DAILY_MAXIMUM_MG if name in drug)


def _above_daily_maximum(drug: str, order: Dict[str, Any]) -> bool:
    """Whether the order gives more of the drug in a day than the drug is licensed for."""
    dosage = order.get("dosage")
    if order.get("dosage_unit") != DosageUnit.MG.value or not isinstance(dosage, (int, float)):
        return False
    a_day = dosage * _doses_a_day(order)
    return any(name in drug and a_day > maximum for name, maximum in DAILY_MAXIMUM_MG.items())


def _doses_a_day(order: Dict[str, Any]) -> int:
    """How many times a day the order is given, counting an unrecognised schedule as once."""
    return DOSES_PER_DAY.get(str(order.get("frequency") or ""), 1)


RETINOL = re.compile(r"vitamin a|retinol", re.I)
# WHO caps vitamin A in pregnancy at 10,000 IU a day, against a 200,000 IU treatment dose that is
# teratogenic. Night blindness is still treated, daily and for longer.
RETINOL_TERATOGENIC_IU = 25000.0
RETINOL_IN_PREGNANCY = {"dosage": 10000.0, "dosage_unit": "IU", "route": "oral",
                        "frequency": ONCE_DAILY, "duration": "14 days"}


def _is_pregnant(event: Dict[str, Any]) -> bool:
    """Whether this encounter records the patient as pregnant."""
    recorded = " ".join(entry.get("name") or "" for entry in (event.get("metadata") or {}).get("diagnoses") or [])
    return "pregnan" in recorded.lower()


def _cap_retinol_in_pregnancy(order: Dict[str, Any], event: Dict[str, Any], tally: Counter) -> bool:
    """Bring a teratogenic vitamin A dose down to the daily dose used in pregnancy.

    Args:
        order: One medication order, updated in place.
        event: The encounter it belongs to, read for a recorded pregnancy.
        tally: Counter of what was corrected, updated in place.

    Returns:
        Whether the order changed.
    """
    if not RETINOL.search(order.get("drug_name") or "") or not _is_pregnant(event):
        return False
    if float(order.get("dosage") or 0.0) < RETINOL_TERATOGENIC_IU:
        return False
    order.update(RETINOL_IN_PREGNANCY)
    tally["a teratogenic vitamin A dose given in pregnancy"] += 1
    return True


def _treats_hiv(event: Dict[str, Any]) -> bool:
    """Whether this visit is about HIV, rather than the hepatitis B tenofovir also treats.

    Tenofovir alone is a correct, complete treatment for chronic hepatitis B, so a lone
    tenofovir order is only monotherapy worth completing when the visit is an HIV one.
    """
    metadata = event.get("metadata") or {}
    written = " ".join([metadata.get("linked_condition") or ""]
                       + [diagnosis.get("name") or "" for diagnosis in metadata.get("diagnoses") or []])
    return "hiv" in written.lower()


def _complete_regimen(event: Dict[str, Any], orders: List[Dict[str, Any]], tally: Counter) -> int:
    """Give a lone antiretroviral the partners that make it a regimen rather than monotherapy."""
    names = [(order.get("drug_name") or "").lower() for order in orders]
    if not any("tenofovir" in name for name in names) or not _treats_hiv(event):
        return 0
    if any(partner in name for name in names for partner in ANTIRETROVIRALS):
        return 0
    template = next(order for order in orders if "tenofovir" in (order.get("drug_name") or "").lower())
    for drug, dosage, unit in REGIMEN_PARTNERS:
        orders.append({**template, "drug_name": drug, "dosage": dosage, "dosage_unit": unit,
                       "route": "oral", "frequency": ONCE_DAILY, "duration": "long-term"})
    tally["antiretroviral monotherapy completed into a regimen"] += 1
    return len(REGIMEN_PARTNERS)


def fix_cohort(name: str, dry_run: bool) -> Counter:
    """Correct one cohort's prescriptions.

    Args:
        name: `train` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr = json.loads(EMR_FILES[name].read_text(encoding="utf-8"))
    weights = {patient["mrn_no"]: patient.get("weight_kg")
               for patient in json.loads(PATIENT_FILES[name].read_text(encoding="utf-8"))}
    tally: Counter = Counter()
    for mrn, events in emr.items():
        correct_orders(events, weights.get(mrn), tally)
    if not dry_run:
        write(EMR_FILES[name], emr)
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["train", "eval", "both"], default="both")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for name in (["train", "eval"] if arguments.cohort == "both" else [arguments.cohort]):
        tally = fix_cohort(name, arguments.dry_run)
        print(f"{name}: {sum(tally.values())} orders corrected")
        for reason, count in tally.most_common():
            print(f"  {count:>5}  {reason}")


if __name__ == "__main__":
    main()
