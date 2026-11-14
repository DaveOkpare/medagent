"""A child's paracetamol dose answers to the weight recorded at its own visit.

The ceiling is fifteen milligrams per kilogram per dose, and it is a paediatric rule in both
of its terms. Of the 566 orders above the line, 451 belong to adults and 25 to adolescents of
fifty kilograms or more -- a flat gram that the per-kilogram arithmetic has nothing to say
about, and what the corpus itself writes for a seventeen-year-old of 63 kg five times over.

The other 90 are read against the rounding the corpus writes with. These doses go to the
nearest ten milligrams, so a dose computed at the ceiling and rounded up sits up to ten
milligrams over it -- a third of a milligram per kilogram in a thirty-kilogram child, and two
whole milligrams per kilogram in a five-kilogram infant. 78 are inside that step, which is the
ceiling itself expressed in the units the order is written in.

Twelve were beyond it and are repaired, on top of the six young children repaired before them.
The guard below holds the line where rounding puts it, so it neither waves through a real
overdose nor reports the corpus's own arithmetic back at it.

A restatement is checked against its own row. The order is not the only home a dose has, and
EV000359's encounter summary went on quoting 720 mg after the order, the plan line and the
medication highlight had all moved -- a fourth copy the plan-restatement suite does not
read. The last test below reads every anchor the roster names and asserts the old spelling
is gone.

Beyond the roster the order is the only thing checked. A note's milligram figure beside the
drug name is as often a tablet strength, a syrup's concentration, or the per-kilogram rule
written out -- "paracetamol 15 mg/kg" -- as it is this visit's dose, so reading prose figures
as doses reports the corpus's own vocabulary back at it.
"""

import json
import pathlib

import pytest

from sampling.let_a_childs_dose_answer_to_the_weight_beside_it import AS_A_DOSE_IS_SETTLED

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
THE_COHORT_OF = {"PT": "main", "EV": "eval"}
WHAT_A_CHILD_MAY_HAVE_PER_KILOGRAM_MG = 15.0
# From this age the flat gram is the standard dose whatever the body weight. The threshold was
# 12, which read an adolescent's body as an adult's and let twelve orders through -- PT000322's
# 13-year-old on 1,000 mg every six hours at 45 kg among them. The corpus settles it: of its 42
# orders for a 12-to-17-year-old under 50 kg, 23 are at or under the ceiling and 10 sit exactly
# on it.
THE_ADULT_AGE_YEARS = 18.0
# And from this weight, because the flat gram is correct practice for any body this size: the
# corpus gives it to 25 adolescents of 50 to 63 kg, and to small adults in 41 of their 59
# orders. Without this gate the age threshold alone would report all 25 of them.
WHERE_AN_ADULT_DOSE_BEGINS_KG = 50.0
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
        in_milligrams = (medication.get("dosage_unit") or "").strip() == "mg"
        if isinstance(dose, (int, float)) and in_milligrams:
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
                if not weight or weight >= WHERE_AN_ADULT_DOSE_BEGINS_KG:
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
            counted += sum(
                1 for visit in visits
                if 0 < ((visit.get("vitals") or {}).get("weight_kg") or 0)
                < WHERE_AN_ADULT_DOSE_BEGINS_KG
                and any(True for _ in the_paracetamol_orders_of(visit)))
    assert counted, "no child is ordered paracetamol, so this guard checks nothing"


@pytest.mark.parametrize("row", [row for rows in AS_A_DOSE_IS_SETTLED.values() for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_no_home_of_a_moved_dose_still_quotes_the_old_one(row):
    """Every anchor the roster names reads as the settled dose, in every home it has."""
    charts, records = (json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
                       for name in COHORTS[THE_COHORT_OF[row.mrn[:2]]])
    visit = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    item = next(one for one in next(profile for profile in records
                                    if profile["mrn_no"] == row.mrn)["expected_event_timeline"]
                if one["event_index"] == row.at)
    # Joined rather than dumped, because an anchor carries the narrow no-break space the
    # corpus writes between a figure and its unit, which `json.dumps` escapes.
    homes = {
        "the plan line": (row.in_the_note, " ".join(
            said for said in visit["note"]["note"].values() if isinstance(said, str))),
        "the medication highlight": (row.in_the_highlight, " ".join(
            (item.get("key_highlights") or {}).get("medication_highlights") or ())),
        "the encounter summary": (row.in_the_summary, item.get("encounter_summary") or ""),
    }
    for home, (anchor, text) in homes.items():
        if anchor is None:
            continue
        was, instead = anchor
        assert was not in text, f"{row.mrn} e{row.at} {home} still reads {was!r}"
        assert instead in text, f"{row.mrn} e{row.at} {home} does not read {instead!r}"
