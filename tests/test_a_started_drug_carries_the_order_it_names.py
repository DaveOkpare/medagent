"""A drug a visit says it started is in that visit's orders, at a dose its body allows.

The first invariant pins the 49 orders added for notes that described starting a drug the
visit never ordered. The next two are the general rules those orders had to be written
against, and each found a dose the corpus had written for the wrong body. The last pins the
one visit whose note named a drug its own course refutes, where writing the order the
sentence asked for would have given a pyelonephritis at creatinine 2.7 mg/dL the one
antibiotic that reaches neither the kidney nor that clearance.
"""

import json
import pathlib

import pytest

from sampling.let_a_started_drug_carry_the_order_it_names import (
    AS_AN_ORDER_IS_OWED,
    AS_A_DRUG_IS_NAMED,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
CHART_FILES = {"train": "emr.json", "eval": "emr_eval.json"}
# The weight bands the corpus's own 135 artemether-lumefantrine orders follow, as the dose in
# milligrams of artemether below each weight in kilograms.
WHAT_AN_ACT_DOSE_READS = ((15, 20.0), (25, 40.0), (35, 60.0), (float("inf"), 80.0))
# Phenytoin is loaded at 20 mg/kg, rounded to the nearest 50 mg, which the rounding alone
# spreads between 19.2 and 20.5 mg/kg across the corpus's 33 loading doses.
WHAT_A_PHENYTOIN_LOAD_READS_MG_PER_KG = 20.0
WHAT_THE_ROUNDING_ALLOWS = 2.5
A_LOADING_DOSE = "load"


def the_charts(cohort: str) -> dict:
    """Read one cohort's records, keyed by MRN."""
    return json.loads((DATA_DIR / CHART_FILES[cohort]).read_text(encoding="utf-8"))


def every_order_with_a_body(cohort: str):
    """Yield each order in the cohort beside the visit and the weight it was written for."""
    for mrn, series in the_charts(cohort).items():
        for event in series:
            weight = (event.get("vitals") or {}).get("weight_kg")
            for order in event.get("medications") or ():
                yield mrn, event["metadata"]["event_index"], weight, order


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_every_drug_the_notes_started_is_in_the_orders(cohort):
    """Each visit whose note described starting a drug carries an order for it."""
    charts = the_charts(cohort)
    missing = []
    for row in AS_AN_ORDER_IS_OWED[cohort]:
        for event in charts.get(row.mrn) or ():
            if event["metadata"]["event_index"] != row.at:
                continue
            ordered = {(order.get("drug_name") or "").lower()
                       for order in event.get("medications") or ()}
            if not any(row.drug_name.lower() in name for name in ordered):
                missing.append(f"{row.mrn} e{row.at} {row.drug_name}")
    assert not missing, f"{len(missing)} started drugs carry no order: {missing}"


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_an_act_dose_sits_in_the_band_its_weight_names(cohort):
    """Artemether-lumefantrine is dosed by weight band, a child's dose included."""
    wrong = [
        f"{mrn} e{at} {weight} kg -> {order['dosage']} mg, band says {wants}"
        for mrn, at, weight, order in every_order_with_a_body(cohort)
        if weight and order.get("dosage_unit") == "mg"
        and "lumefantrine" in (order.get("drug_name") or "").lower()
        and order.get("dosage") != (wants := next(dose for ceiling, dose
                                                  in WHAT_AN_ACT_DOSE_READS
                                                  if weight < ceiling))
    ]
    assert not wrong, f"{len(wrong)} ACT doses are off their weight band: {wrong}"


@pytest.mark.parametrize("cohort", sorted(CHART_FILES))
def test_a_phenytoin_load_is_twenty_milligrams_a_kilogram(cohort):
    """A loading dose is worked out from the body, which is what makes it a loading dose."""
    wrong = [
        f"{mrn} e{at} {weight} kg -> {order['dosage']} mg"
        f" = {order['dosage'] / weight:.1f} mg/kg"
        for mrn, at, weight, order in every_order_with_a_body(cohort)
        if weight and order.get("dosage_unit") == "mg"
        and (order.get("drug_name") or "").lower().startswith("phenytoin")
        and A_LOADING_DOSE in (order.get("duration") or "").lower()
        and abs(order["dosage"] / weight - WHAT_A_PHENYTOIN_LOAD_READS_MG_PER_KG)
        > WHAT_THE_ROUNDING_ALLOWS
    ]
    assert not wrong, f"{len(wrong)} phenytoin loads are not 20 mg/kg: {wrong}"


@pytest.mark.parametrize("cohort", sorted(AS_A_DRUG_IS_NAMED))
def test_the_narrative_names_the_drug_its_own_course_settles(cohort):
    """The sentence is gone and its replacement is there, once each."""
    row = AS_A_DRUG_IS_NAMED[cohort]
    event = next(one for one in the_charts(cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at)
    written = event["note"]["note"][row.field]
    assert row.said not in written
    assert written.count(row.read_as) == 1
