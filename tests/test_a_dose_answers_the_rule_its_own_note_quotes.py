"""A dose answers the milligrams per kilogram its own note quotes.

Covers `let_a_dose_answer_the_rule_its_own_note_quotes`. The arithmetic is re-derived from each
visit's own charted weight rather than compared with the roster's words, so a later change to a
weight fails here instead of leaving a dose that no longer answers its rule.
"""

import json
import pathlib
import re

import pytest

from sampling.let_a_dose_answer_the_rule_its_own_note_quotes import (
    A_DOSE_REWRITTEN,
    A_PASSAGE_REWRITTEN,
    WHERE_THE_PLAN_SUMS_IT_UP,
    the_dose_rewritten,
    the_entry_at,
    the_order_at,
    the_passage_rewritten,
    the_visit_at,
    where_the_reading_sits,
)
from sampling.let_the_highlight_name_the_drug_the_visit_ordered import the_order_as_a_highlight

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
MG_PER_UNIT = {"mg": 1.0, "g": 1000.0, "mcg": 0.001}
# What each corrected order must come to per kilogram, as (drug, floor, ceiling) mg/kg per dose.
WHAT_THE_RULE_ALLOWS = {
    "ceftriaxone": (50.0, 110.0),      # 100 mg/kg/day for meningitis in a child, 50-80 otherwise
    "diazepam": (0.15, 0.35),          # 0.2-0.3 mg/kg intravenously
    "morphine": (0.05, 0.2),           # 0.1 mg/kg, which this plan asks for
    "praziquantel": (33.0, 45.0),      # 40 mg/kg in whole 600 mg tablets
}
A_WHOLE_TABLET_MG = 600.0


@pytest.fixture(scope="module")
def charts():
    main = json.loads((DATA_DIR / "emr.json").read_text(encoding="utf-8"))
    main.update(json.loads((DATA_DIR / "emr_eval.json").read_text(encoding="utf-8")))
    return main


@pytest.fixture(scope="module")
def records():
    both = {one["mrn_no"]: one
            for one in json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))}
    both.update({one["mrn_no"]: one
                 for one in json.loads((DATA_DIR / "patient_eval.json").read_text(encoding="utf-8"))})
    return both


def the_single_dose_mg(order):
    """One order's dose in milligrams, or `None` where it is not written in a mass unit."""
    dose, unit = order.get("dosage"), str(order.get("dosage_unit") or "").strip()
    if not isinstance(dose, (int, float)) or unit not in MG_PER_UNIT:
        return None
    return dose * MG_PER_UNIT[unit]


@pytest.mark.parametrize("row", A_DOSE_REWRITTEN, ids=lambda r: f"{r.mrn}-E{r.at}-{r.drug}")
def test_the_order_now_holds_the_new_figure(charts, row):
    order = the_order_at(the_visit_at(charts[row.mrn], row.at), row.drug)
    assert order is not None
    assert order["dosage"] == row.dosage
    assert order["dosage_unit"] == row.unit


@pytest.mark.parametrize("row", A_DOSE_REWRITTEN, ids=lambda r: f"{r.mrn}-E{r.at}-{r.drug}")
def test_the_figure_answers_the_rule_for_the_charted_weight(charts, row):
    """Each corrected dose is inside the band its own note's rule describes."""
    visit = the_visit_at(charts[row.mrn], row.at)
    weight = (visit.get("vitals") or {}).get("weight_kg")
    assert isinstance(weight, (int, float)) and weight > 0
    single = the_single_dose_mg(the_order_at(visit, row.drug))
    floor, ceiling = WHAT_THE_RULE_ALLOWS[row.drug]
    assert floor <= single / weight <= ceiling, \
        f"{row.mrn} E{row.at} {row.drug} is {single / weight:.2f} mg/kg at {weight} kg"


@pytest.mark.parametrize("row", [one for one in A_DOSE_REWRITTEN if one.drug == "praziquantel"],
                         ids=lambda r: f"{r.mrn}-E{r.at}")
def test_a_praziquantel_is_a_whole_number_of_tablets(charts, row):
    """The drug comes as 600 mg tablets, so a dose that is not a multiple cannot be given."""
    single = the_single_dose_mg(the_order_at(the_visit_at(charts[row.mrn], row.at), row.drug))
    assert single % A_WHOLE_TABLET_MG == 0


@pytest.mark.parametrize("row", A_PASSAGE_REWRITTEN,
                         ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_the_passage_now_reads_the_new_way(charts, records, row):
    if row.field == WHERE_THE_PLAN_SUMS_IT_UP:
        passage = the_entry_at(records[row.mrn], row.at).get(WHERE_THE_PLAN_SUMS_IT_UP) or ""
    else:
        passage = the_visit_at(charts[row.mrn], row.at)["note"]["note"][row.field]
    assert where_the_reading_sits(passage, row.instead) >= 0
    assert where_the_reading_sits(passage, row.was) < 0


@pytest.mark.parametrize("row", A_PASSAGE_REWRITTEN,
                         ids=lambda r: f"{r.mrn}-E{r.at}-{r.field}")
def test_a_new_reading_is_not_hidden_inside_the_old_one(row):
    """A replacement its own anchor contains leaves the old reading in the text."""
    assert row.instead not in row.was
    assert row.was not in row.instead


def test_a_space_is_read_as_any_other():
    """The corpus writes a narrow no-break space where a roster string writes a plain one."""
    assert where_the_reading_sits("ceftriaxone 2 g once", "ceftriaxone 2 g once") == 0
    assert where_the_reading_sits("ceftriaxone 2 g once", "ceftriaxone 2 g once") == 0
    assert where_the_reading_sits("ceftriaxone 3 g once", "ceftriaxone 2 g once") < 0


def test_the_highlight_names_the_corrected_dose(charts, records):
    """A timeline medication highlight states the dose the order now holds."""
    for row in A_DOSE_REWRITTEN:
        visit = the_visit_at(charts[row.mrn], row.at)
        entry = the_entry_at(records[row.mrn], row.at)
        wanted = the_order_as_a_highlight(the_order_at(visit, row.drug))
        highlights = (entry.get("key_highlights") or {}).get("medication_highlights") or []
        naming = [one for one in highlights if row.drug in str(one).lower()]
        assert naming, f"{row.mrn} E{row.at} has no highlight for {row.drug}"
        assert all(one == wanted for one in naming), f"{row.mrn} E{row.at}: {naming} != {wanted!r}"


def test_the_pass_settles(charts, records):
    """Re-reading a corrected order or passage moves nothing."""
    for row in A_DOSE_REWRITTEN:
        assert not the_dose_rewritten(the_visit_at(charts[row.mrn], row.at), row)
    for row in A_PASSAGE_REWRITTEN:
        if row.field != WHERE_THE_PLAN_SUMS_IT_UP:
            assert not the_passage_rewritten(the_visit_at(charts[row.mrn], row.at), row)


def test_the_two_adult_records_no_longer_quote_a_childs_rule(charts):
    """Nine grams of ceftriaxone is what 100 mg/kg comes to for a man of ninety-two."""
    for mrn, at in (("PT000005", 23), ("EV000137", 5)):
        reason = the_visit_at(charts[mrn], at)["note"]["note"]["reason"]
        assert where_the_reading_sits(reason, "100 mg/kg") < 0
        assert where_the_reading_sits(reason, "ceftriaxone 2 g") >= 0


def test_a_gentamicin_states_the_dose_its_own_rule_gives(charts):
    """Three notes order 320 mg at five milligrams per kilogram; only one body weighs that."""
    for mrn, at, weight, dose in (("PT001057", 1, 53.2, 260.0), ("PT001068", 1, 55.9, 280.0)):
        visit = the_visit_at(charts[mrn], at)
        assert (visit.get("vitals") or {}).get("weight_kg") == weight
        assert the_order_at(visit, "gentamicin")["dosage"] == dose
        # This pass writes its rows with plain spaces, as its own anchors are read.
        plan = visit["note"]["note"]["plan"]
        assert f"{dose:g} mg" in plan and "320" not in plan
        # The rule the sentence quotes is what the order answers to, within a milligram per kilo.
        assert abs(dose / weight - 5.0) < 1.0


def test_the_body_that_weighs_the_template_figure_keeps_it(charts):
    """PT001247 is 63.3 kg, where five milligrams per kilogram is the 320 mg it orders."""
    visit = the_visit_at(charts["PT001247"], 1)
    assert the_order_at(visit, "gentamicin")["dosage"] == 320.0
    assert "320" in visit["note"]["note"]["plan"]
