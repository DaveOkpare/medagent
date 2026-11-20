"""A visit that states a pregnancy does not order a drug the pregnancy forbids.

Covers `let_an_order_answer_to_the_gestation_its_note_states`: five held orders, two swapped, one
premise moved, and the planned summaries and highlights that follow each.
"""

import re
from functools import lru_cache
from pathlib import Path

import pytest

from data.corpus_files import read
from sampling.let_an_order_answer_to_the_gestation_its_note_states import (
    AS_THE_ORDER_IS_HELD,
    AS_THE_ORDER_IS_SWAPPED,
    AS_THE_PASSAGE_SHOULD_READ,
    AS_THE_TIMELINE_SHOULD_READ,
    COHORT_FILES,
    HIGHLIGHT_FIELD,
    ORDERS_HELD,
    ORDERS_SWAPPED,
    PREMISES_MOVED,
    RECORDS_THEY_SIT_IN,
    SUMMARY_FIELD,
    AsTheOrderIsHeld,
    AsTheOrderIsSwapped,
    AsThePassageShouldRead,
    AsTheTimelineShouldRead,
    the_order_held,
    the_order_swapped,
    the_passage_of,
    the_planned_entry,
    the_rows_unplaced,
    the_timeline_of,
    the_visit_at,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"
NYSTATIN = AsTheOrderIsSwapped("X", 1, "fluconazole", "nystatin oral suspension", 100000.0, "IU",
                               "oral", "four times daily", "7 days")


@lru_cache(maxsize=None)
def _cohort_pair():
    """Every cohort's patients and charts, merged by record number."""
    patients, charts = {}, {}
    for patients_file, chart_file in COHORT_FILES.values():
        patients.update({one["mrn_no"]: one for one in read(DATA_DIR / patients_file)})
        charts.update(read(DATA_DIR / chart_file))
    return patients, charts


def _visit(mrn, index):
    return the_visit_at(_cohort_pair()[1][mrn], index)


def _visit_with(orders, plan="", note_field="plan"):
    return {"metadata": {"event_index": 1}, "medications": orders,
            "note": {"note": {note_field: plan}}}


def test_the_roster_is_the_size_the_census_states():
    assert len(AS_THE_ORDER_IS_HELD) == ORDERS_HELD
    assert len(AS_THE_ORDER_IS_SWAPPED) == ORDERS_SWAPPED
    assert len([r for r in AS_THE_PASSAGE_SHOULD_READ if "pregnant" in r.was]) == PREMISES_MOVED


def test_the_rows_sit_in_the_records_the_census_names():
    mrns = {r.mrn for r in AS_THE_ORDER_IS_HELD + AS_THE_ORDER_IS_SWAPPED
            + AS_THE_PASSAGE_SHOULD_READ}
    assert len(mrns) == RECORDS_THEY_SIT_IN


def test_a_held_order_is_gone_and_the_rest_of_the_regimen_stays():
    visit = _visit_with([{"drug_name": "Tamoxifen"}, {"drug_name": "folic acid"}])
    assert the_order_held(visit, AsTheOrderIsHeld("X", 1, "tamoxifen"))
    assert [order["drug_name"] for order in visit["medications"]] == ["folic acid"]


def test_holding_an_order_that_is_already_gone_changes_nothing():
    visit = _visit_with([{"drug_name": "folic acid"}])
    assert not the_order_held(visit, AsTheOrderIsHeld("X", 1, "tamoxifen"))


def test_a_swap_writes_the_whole_order_not_just_the_name():
    visit = _visit_with([{"drug_name": "fluconazole", "dosage": 200.0, "dosage_unit": "mg",
                          "route": "oral", "frequency": "once daily", "duration": "14 days",
                          "adherence_status_verified": True}])
    assert the_order_swapped(visit, NYSTATIN)
    assert visit["medications"][0] == {
        "drug_name": "nystatin oral suspension", "dosage": 100000.0, "dosage_unit": "IU",
        "route": "oral", "frequency": "four times daily", "duration": "7 days",
        "adherence_status_verified": True}


def test_swapping_an_order_twice_is_a_no_op_the_second_time():
    visit = _visit_with([{"drug_name": "fluconazole"}])
    the_order_swapped(visit, NYSTATIN)
    assert not the_order_swapped(visit, NYSTATIN)


def test_a_passage_is_rewritten_across_the_spacings_a_note_is_written_with():
    visit = _visit_with([], "continue hydroxyurea 1000 mg PO daily and more")
    row = AsThePassageShouldRead("X", 1, "plan", "continue hydroxyurea 1000 mg PO daily",
                                 "hold hydroxyurea")
    assert the_passage_of(visit, row)
    assert visit["note"]["note"]["plan"] == "hold hydroxyurea and more"


def test_a_passage_that_already_reads_the_new_way_is_left_alone():
    visit = _visit_with([], "hold hydroxyurea and more")
    row = AsThePassageShouldRead("X", 1, "plan", "continue hydroxyurea", "hold hydroxyurea")
    assert not the_passage_of(visit, row)


def test_a_missing_field_is_not_a_passage_to_rewrite():
    visit = _visit_with([], "text", note_field="subjective")
    row = AsThePassageShouldRead("X", 1, "plan", "text", "other")
    assert not the_passage_of(visit, row)


def test_a_timeline_summary_follows_the_order():
    entry = {SUMMARY_FIELD: "analgesia, continue hydroxyurea.", "key_highlights": {}}
    row = AsTheTimelineShouldRead("X", 1, SUMMARY_FIELD, "continue hydroxyurea.", "held.")
    assert the_timeline_of(entry, row)
    assert entry[SUMMARY_FIELD] == "analgesia, held."


def test_a_highlight_the_row_empties_is_dropped_from_its_list():
    entry = {"key_highlights": {HIGHLIGHT_FIELD: ["morphine 5 mg", "hydroxyurea 1000 mg"]}}
    row = AsTheTimelineShouldRead("X", 1, HIGHLIGHT_FIELD, "hydroxyurea 1000 mg", "")
    assert the_timeline_of(entry, row)
    assert entry["key_highlights"][HIGHLIGHT_FIELD] == ["morphine 5 mg"]


def test_a_highlight_the_row_renames_keeps_its_place():
    entry = {"key_highlights": {HIGHLIGHT_FIELD: ["a", "ibuprofen", "b"]}}
    row = AsTheTimelineShouldRead("X", 1, HIGHLIGHT_FIELD, "ibuprofen", "paracetamol")
    the_timeline_of(entry, row)
    assert entry["key_highlights"][HIGHLIGHT_FIELD] == ["a", "paracetamol", "b"]


@pytest.mark.parametrize("row", AS_THE_ORDER_IS_HELD, ids=lambda r: f"{r.mrn}-{r.index}")
def test_no_held_order_is_still_given(row):
    drugs = [str(order.get("drug_name") or "").lower()
             for order in _visit(row.mrn, row.index).get("medications") or []]
    assert row.drug not in drugs


@pytest.mark.parametrize("row", AS_THE_ORDER_IS_HELD, ids=lambda r: f"{r.mrn}-{r.index}")
def test_a_held_visit_says_in_its_plan_that_the_drug_is_held(row):
    plan = _visit(row.mrn, row.index)["note"]["note"]["plan"].lower()
    assert re.search(rf"hold {row.drug}|{row.drug} (?:is )?held", plan)


@pytest.mark.parametrize("row", AS_THE_ORDER_IS_SWAPPED, ids=lambda r: f"{r.mrn}-{r.index}")
def test_a_swapped_order_reads_whole_in_the_corpus_idiom(row):
    orders = {str(order["drug_name"]).lower(): order
              for order in _visit(row.mrn, row.index)["medications"]}
    assert row.was not in orders
    given = orders[row.drug]
    assert (given["dosage"], given["dosage_unit"], given["route"], given["frequency"],
            given["duration"]) == (row.dosage, row.unit, row.route, row.frequency, row.duration)


@pytest.mark.parametrize("row", AS_THE_PASSAGE_SHOULD_READ, ids=lambda r: f"{r.mrn}-{r.index}")
def test_a_rewritten_passage_says_the_new_thing_and_not_the_old(row):
    written = _visit(row.mrn, row.index)["note"]["note"][row.field]
    flat = re.sub(r"[\s  ]+", " ", written).replace("‑", "-")
    assert re.sub(r"[\s  ]+", " ", row.instead) in flat
    assert re.sub(r"[\s  ]+", " ", row.was).replace("‑", "-") not in flat


@pytest.mark.parametrize("row", AS_THE_TIMELINE_SHOULD_READ, ids=lambda r: f"{r.mrn}-{r.index}-{r.field[:4]}")
def test_a_planned_entry_follows_the_order(row):
    patients, _ = _cohort_pair()
    entry = the_planned_entry(patients[row.mrn], row.index)
    texts = ([entry[SUMMARY_FIELD]] if row.field == SUMMARY_FIELD
             else entry["key_highlights"][row.field])
    assert all(row.was not in text for text in texts)
    if row.instead:
        assert any(row.instead in text for text in texts)


def test_the_pregnant_cholera_patient_is_the_bank_officer_her_record_holds():
    patients, _ = _cohort_pair()
    assert patients["PT000948"]["pregnancy_status"] == "No current or prior pregnancy"
    text = _visit("PT000948", 1)["note"]["note"]["subjective"]
    assert "pregnant" not in text and "university student" not in text


def test_the_breast_cancer_record_keeps_tamoxifen_outside_the_pregnancy():
    given = [visit["metadata"]["event_index"] for visit in _cohort_pair()[1]["PT000371"]
             if any(order["drug_name"] == "tamoxifen" for order in visit.get("medications") or [])]
    assert given, "tamoxifen is still her chronic therapy"
    assert 20 not in given


def test_no_roster_row_is_anchored_on_words_the_record_no_longer_holds():
    for patients_file, chart_file in COHORT_FILES.values():
        assert the_rows_unplaced(read(DATA_DIR / patients_file), read(DATA_DIR / chart_file)) == []
