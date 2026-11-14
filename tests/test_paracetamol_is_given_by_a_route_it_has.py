"""Paracetamol is given by a route it has, and stepped down to a dose it has.

Covers `let_paracetamol_be_given_by_a_route_it_has`: five intramuscular paracetamol orders in a
drug with no intramuscular formulation, and the diclofenac step-down two of them inherited.
"""

import pathlib
import re

import pytest

from data.corpus_files import read
from sampling.let_paracetamol_be_given_by_a_route_it_has import (
    AS_A_ROUTE_IS_GIVEN,
    A_DICLOFENAC_STEP_DOWN,
    BY_INJECTION,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"train": ("emr.json", "patients.json"), "eval": ("emr_eval.json", "patient_eval.json")}
# Drugs the corpus orders that have no intramuscular formulation at all.
NO_INTRAMUSCULAR_FORM = ("paracetamol", "acetaminophen", "metformin", "atorvastatin",
                         "lisinopril", "amlodipine", "levothyroxine", "lactulose", "warfarin")
# No adult in the corpus takes less than this much paracetamol at a dose.
WHAT_AN_ADULT_TAKES_AT_LEAST_MG = 100.0
THE_ADULT_AGE_YEARS = 18.0
# Not a per-kilogram rule written out: three notes read "paracetamol 15 mg/kg", which is
# the ceiling and not a dose, and a pattern stopping at the unit reads it as fifteen.
A_PARACETAMOL_DOSE_IN_PROSE = re.compile(
    r"(?i)paracetamol\s+(\d+(?:\.\d+)?)[\s\u00a0\u202f]*mg\b"
    r"(?![\s\u00a0\u202f]*(?:/|per[\s\u00a0\u202f])[\s\u00a0\u202f]*kg)")


def the_cohort(cohort: str):
    """Read one cohort's charts and the ages its profiles carry."""
    charts, records = (read(DATA_DIR / name)
                       for name in COHORTS[cohort])
    return charts, {one["mrn_no"]: one.get("age") for one in records}


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_order_gives_a_drug_by_a_route_it_has_no_form_for(cohort):
    """An intramuscular paracetamol is not a thing that exists."""
    charts, _ages = the_cohort(cohort)
    wrong = [f"{mrn} e{event['metadata']['event_index']} {order['drug_name']}"
             for mrn, series in charts.items()
             for event in series
             for order in event.get("medications") or ()
             if order.get("route") == BY_INJECTION
             and any(drug in (order.get("drug_name") or "").lower()
                     for drug in NO_INTRAMUSCULAR_FORM)]
    assert not wrong, "\n".join(wrong)


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_paracetamol_order_steps_down_to_a_diclofenac_dose(cohort):
    """The string belongs to diclofenac, where 50 mg three times daily is right."""
    charts, _ages = the_cohort(cohort)
    inherited = [f"{mrn} e{event['metadata']['event_index']}"
                 for mrn, series in charts.items()
                 for event in series
                 for order in event.get("medications") or ()
                 if "paracetamol" in (order.get("drug_name") or "").lower()
                 and order.get("duration") == A_DICLOFENAC_STEP_DOWN]
    assert not inherited, "\n".join(inherited)


@pytest.mark.parametrize("cohort", sorted(COHORTS))
def test_no_adult_takes_a_paracetamol_dose_below_a_hundred_milligrams(cohort):
    """In the orders and in the prose alike, which is where the fifty was written out."""
    charts, ages = the_cohort(cohort)
    low = []
    for mrn, series in charts.items():
        if (ages.get(mrn) or 0) < THE_ADULT_AGE_YEARS:
            continue
        for event in series:
            for order in event.get("medications") or ():
                if ("paracetamol" in (order.get("drug_name") or "").lower()
                        and order.get("dosage_unit") == "mg"
                        and order.get("dosage", 0) < WHAT_AN_ADULT_TAKES_AT_LEAST_MG):
                    low.append(f"{mrn} e{event['metadata']['event_index']} order "
                               f"{order['dosage']} mg")
            for said in (((event.get("note") or {}).get("note")) or {}).values():
                if not isinstance(said, str):
                    continue
                for found in A_PARACETAMOL_DOSE_IN_PROSE.finditer(said):
                    if float(found.group(1)) < WHAT_AN_ADULT_TAKES_AT_LEAST_MG:
                        low.append(f"{mrn} e{event['metadata']['event_index']} prose "
                                   f"{found.group(0)!r}")
    assert not low, "\n".join(low)


@pytest.mark.parametrize("row", [row for rows in AS_A_ROUTE_IS_GIVEN.values() for row in rows],
                         ids=lambda row: f"{row.mrn}-{row.at}")
def test_every_settled_visit_names_the_route_its_order_carries(row):
    """The prose and the order agree, and both read intravenous."""
    cohort = "train" if row.mrn.startswith("PT") else "eval"
    charts, _ages = the_cohort(cohort)
    event = next(one for one in charts[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    routes = {order["route"] for order in event["medications"]
              if "paracetamol" in order["drug_name"].lower()}
    assert BY_INJECTION not in routes
    if row.said:
        assert row.said not in event["note"]["note"][row.field]
        assert row.read_as in event["note"]["note"][row.field]
