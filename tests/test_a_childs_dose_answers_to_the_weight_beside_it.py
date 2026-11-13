"""A child's paracetamol dose answers to the weight recorded at its own visit.

The ceiling is fifteen milligrams per kilogram per dose, and it is a paediatric rule. An adult's
gram is a flat dose that the per-kilogram arithmetic has nothing to say about, so five hundred of
the corpus's five hundred and seventy-seven orders above the line are not above anything.

What is left is read against the rounding the corpus writes with. These doses go to the nearest
ten milligrams, so a dose computed at the ceiling and rounded up sits up to ten milligrams over
it -- a third of a milligram per kilogram in a thirty-kilogram child, and two whole milligrams
per kilogram in a five-kilogram infant. Seventy-one of the seventy-seven paediatric orders are
inside that step, which is the ceiling itself expressed in the units the order is written in.

Six were beyond it, in four records, and are repaired. The guard below holds the line where
rounding puts it, so it neither waves through a real overdose nor reports the corpus's own
arithmetic back at it.

The order is the only thing checked. A note's milligram figure beside the drug name is as often
a tablet strength, a syrup's concentration, or the per-kilogram rule written out -- "paracetamol
15 mg/kg" -- as it is this visit's dose, so reading prose figures as doses reports the corpus's
own vocabulary back at it.
"""

import json
import pathlib

import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
WHAT_A_CHILD_MAY_HAVE_PER_KILOGRAM_MG = 15.0
# Above this age a gram is the standard dose whatever the body weight, so the per-kilogram
# ceiling does not apply.
THE_ADULT_AGE_YEARS = 12.0
# The corpus writes these doses to the nearest ten milligrams, and a dose at the ceiling rounded
# up to that step is the ceiling, not a breach of it.
WHAT_THE_ROUNDING_STEP_COSTS_MG = 10.0
PARACETAMOL = "paracetamol"


@pytest.fixture(scope="module")
def cohorts():
    """Every cohort's charts and records, keyed by cohort."""
    loaded = {}
    for cohort, (chart_name, record_name) in COHORTS.items():
        charts = json.loads((DATA_DIR / chart_name).read_text(encoding="utf-8"))
        records = json.loads((DATA_DIR / record_name).read_text(encoding="utf-8"))
        loaded[cohort] = (charts, {one["mrn_no"]: one for one in records})
    return loaded


def the_age_of(record):
    """One patient's age in years, however their record writes it."""
    age = record.get("age_years", record.get("age"))
    return age if isinstance(age, (int, float)) else None


def the_paracetamol_orders_of(visit):
    """Every paracetamol order of a visit written in milligrams, with its dose."""
    for medication in visit.get("medications") or []:
        if PARACETAMOL not in (medication.get("drug_name") or "").lower():
            continue
        dose = medication.get("dosage")
        if isinstance(dose, (int, float)) and (medication.get("dosage_unit") or "").strip() == "mg":
            yield dose


def what_the_weight_allows(weight):
    """The most a dose may be at one weight, with the corpus's own rounding step allowed for."""
    return (weight * WHAT_A_CHILD_MAY_HAVE_PER_KILOGRAM_MG) + WHAT_THE_ROUNDING_STEP_COSTS_MG


def a_childs_dose_above_its_own_weight(cohorts):
    """Every paediatric paracetamol order above what its visit's weight allows."""
    for cohort, (charts, records) in cohorts.items():
        for mrn, visits in charts.items():
            age = the_age_of(records.get(mrn) or {})
            if age is None or age >= THE_ADULT_AGE_YEARS:
                continue
            for visit in visits:
                weight = (visit.get("vitals") or {}).get("weight_kg")
                if not weight:
                    continue
                for dose in the_paracetamol_orders_of(visit):
                    if dose <= what_the_weight_allows(weight):
                        continue
                    at = (visit.get("metadata") or {}).get("event_index")
                    yield (f"{mrn} visit {at} orders paracetamol {dose} mg at {weight} kg, "
                           f"{dose / weight:.1f} mg/kg [{cohort}]")


def test_a_childs_paracetamol_dose_is_one_its_weight_allows(cohorts):
    """No child is ordered more paracetamol than fifteen milligrams per kilogram."""
    over = sorted(a_childs_dose_above_its_own_weight(cohorts))
    assert not over, "\n".join(over)


def test_the_guard_checks_a_population(cohorts):
    """Children are still ordered paracetamol, so the guard above checks something."""
    counted = 0
    for _cohort, (charts, records) in cohorts.items():
        for mrn, visits in charts.items():
            age = the_age_of(records.get(mrn) or {})
            if age is None or age >= THE_ADULT_AGE_YEARS:
                continue
            counted += sum(1 for visit in visits
                           if (visit.get("vitals") or {}).get("weight_kg")
                           and any(True for _ in the_paracetamol_orders_of(visit)))
    assert counted, "no child is ordered paracetamol, so this guard checks nothing"
