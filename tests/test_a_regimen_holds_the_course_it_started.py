"""A regimen holds the course the record started it on.

PT000456 alternated between two antiplatelets across eleven visits of post-stroke care and dropped
a statin dose its own plans said to raise; PT000441 swapped statin for one visit between two that
named the other. No note anywhere gave a reason for any of it.
"""

import functools
import json
import pathlib

import pytest

from sampling.let_a_regimen_hold_the_course_it_started import (
    AS_THE_COURSE_IS_GIVEN,
    AS_THE_ORDER_READS,
    AS_THE_PLAN_NAMES_IT,
    VISITS_THAT_STRAYED,
    the_course_settled,
    the_order_settled,
    the_plan_settled,
)

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "src" / "data"
COHORTS = {"main": "emr.json", "eval": "emr_eval.json"}
AN_ANTIPLATELET = {"aspirin", "clopidogrel"}
A_STATIN = {"atorvastatin", "simvastatin", "rosuvastatin"}


@functools.lru_cache(maxsize=None)
def _cohort(cohort):
    """Read one cohort's charts once: each is tens of megabytes."""
    return json.loads((DATA_DIR / COHORTS[cohort]).read_text(encoding="utf-8"))


def _the_visit(row):
    return next(one for one in _cohort(row.cohort)[row.mrn]
                if (one.get("metadata") or {}).get("event_index") == row.at)


def _drugs_of(mrn, cohort, family):
    for encounter in _cohort(cohort)[mrn]:
        for order in encounter.get("medications") or ():
            if order["drug_name"] in family:
                yield (encounter["metadata"]["event_index"], order["drug_name"], order["dosage"])


def test_the_post_stroke_record_takes_one_antiplatelet_throughout():
    named = {drug for _, drug, _ in _drugs_of("PT000456", "main", AN_ANTIPLATELET)}
    assert named == {"aspirin"}


def test_the_post_stroke_statin_never_falls_below_the_dose_it_was_raised_to():
    doses = [dose for _, _, dose in _drugs_of("PT000456", "main", A_STATIN)]
    assert doses == sorted(doses), doses


def test_the_other_record_takes_one_statin_throughout():
    named = {drug for _, drug, _ in _drugs_of("PT000441", "main", A_STATIN)}
    assert named == {"atorvastatin"}


def test_every_moved_order_reads_the_drug_its_record_runs_on():
    for row in AS_THE_ORDER_READS:
        held = [order for order in _the_visit(row).get("medications") or ()
                if order["drug_name"] == row.instead]
        assert held, (row.mrn, row.at)
        assert any(order["dosage"] == row.dosage for order in held), (row.mrn, row.at)


def test_every_plan_names_a_drug_its_visit_orders():
    for row in AS_THE_PLAN_NAMES_IT:
        written = ((_the_visit(row).get("note") or {}).get("note") or {})[row.field]
        assert row.instead in written, (row.mrn, row.at)
        assert row.was not in written, (row.mrn, row.at)


def test_the_second_episode_is_dosed_again():
    row = AS_THE_COURSE_IS_GIVEN[0]
    held = [order["drug_name"] for order in _the_visit(row).get("medications") or ()]
    assert row.order["drug_name"] in held
    first = next(one for one in _cohort(row.cohort)[row.mrn]
                 if one["metadata"]["event_index"] == row.at - 1)
    assert row.order["drug_name"] in [one["drug_name"] for one in first["medications"]]


def test_a_settled_record_moves_nothing():
    for row in AS_THE_ORDER_READS:
        assert the_order_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)
    for row in AS_THE_PLAN_NAMES_IT:
        assert the_plan_settled(_cohort(row.cohort)[row.mrn], row) == 0, (row.mrn, row.at)
    for row in AS_THE_COURSE_IS_GIVEN:
        assert the_course_settled(_cohort(row.cohort)[row.mrn], row) == 0, row.mrn


def test_a_visit_ordering_neither_drug_is_refused():
    row = AS_THE_ORDER_READS[0]
    encounters = [{"metadata": {"event_index": row.at},
                   "medications": [{"drug_name": "amlodipine", "dosage": 5.0}]}]
    with pytest.raises(ValueError, match="has no"):
        the_order_settled(encounters, row)


def test_a_visit_that_is_not_there_is_refused():
    row = AS_THE_COURSE_IS_GIVEN[0]
    with pytest.raises(ValueError, match="has no visit"):
        the_course_settled([{"metadata": {"event_index": row.at + 500}}], row)


def test_the_census_counts_the_visits_that_strayed():
    assert len({(row.mrn, row.at) for row in AS_THE_ORDER_READS}) == VISITS_THAT_STRAYED
